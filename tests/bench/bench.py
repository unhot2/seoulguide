"""검색 방식 비교 벤치마크.

실행 (프로젝트 루트):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/bench/bench.py

순서
1) dev 로 벡터 방식의 하한선을 정한다 (e5 는 서비스 값 그대로 쓰고 dev 점수만 기록, ko-sroberta 는 dev 격자 탐색).
2) 방식 5개 + 기능 끄기 5개를 dev·test 에서 돌려 지표를 계산한다. 최종 수치는 test 만 본다.
3) results.csv, results.md, 그래프 PNG 3장, runs.jsonl(질문별 결과)을 저장한다.

정답
- gold_rule 이 있는 조건 질문: 규칙(make_questions.match)에 맞는 모든 장소가 2점
- 그 밖의 질문: qrels.jsonl 사람 판정 (0 무관 / 1 관련 / 2 딱 맞음). 판정 없는 카드는 0점으로 세고 '미판정'으로 기록
지표
- answer 질문(정답이 있는 질문): P@4, 카드 정확도(보여 준 카드 중 관련 비율), Hit@4, nDCG@4(등급 2^g-1), MRR
- reject 질문: 거절 정확도(카드 0장으로 답한 비율) / answer 질문: 오거절률(카드 0장 비율)
- 조건 준수율, 원본 일치율, 응답 시간 p50/p95 (서버 없이 검색 함수만, 모델은 미리 로딩)
- 부트스트랩 95% 신뢰구간 (질문 단위 1000회 재표집)
"""
import csv
import importlib.util
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from configs import ABLATIONS, METHODS
from pipeline import ROOT, Pipeline, build

HERE = Path(__file__).resolve().parent
K = 4


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ev = _load("ev", ROOT / "tests/eval_chat.py")
mq = _load("mq", HERE / "make_questions.py")


# ---------------- 정답 ----------------
def load_gold(qs):
    rows = {r["id"]: r for r in mq.load()}
    gold = {}
    for q in qs:
        if q["gold_rule"]:
            gold[q["id"]] = {pid: 2 for pid, r in rows.items() if mq.match(r, q["gold_rule"])}
    review = 0
    path = HERE / "qrels.jsonl"
    if path.exists():
        for l in open(path, encoding="utf-8"):
            j = json.loads(l)
            if j["qid"] in gold and j["qid"] not in {q["id"] for q in qs if not q["gold_rule"]}:
                continue
            gold.setdefault(j["qid"], {})[j["pid"]] = j["grade"]
            review += bool(j.get("needs_review"))
    return gold, rows, review


# ---------------- 지표 ----------------
def ndcg(grades, ideal):
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(sorted(ideal, reverse=True)[:K]))
    return dcg / idcg if idcg else 0.0


def per_question(q, ids, gold):
    g = gold.get(q["id"], {})
    grades = [g.get(i, 0) for i in ids]
    rel = [x >= 1 for x in grades]
    first = next((i for i, r in enumerate(rel) if r), None)
    return {
        "p4": sum(rel) / K,
        "card_prec": sum(rel) / len(ids) if ids else None,
        "hit4": float(any(rel)),
        "ndcg4": ndcg(grades, [v for v in g.values() if v > 0]),
        "mrr": 1 / (first + 1) if first is not None else 0.0,
        "unjudged": sum(1 for i in ids if i not in g) if not q["gold_rule"] else 0,
    }


def compliance(q, out, cards, rows):
    """보여 준 카드가 질문 조건을 지켰는지. 규칙 질문은 규칙, 나머지는 서비스 분석기가 읽은 조건(전체 기능 켠 상태) 기준."""
    ok = 0
    for c in cards:
        if q["gold_rule"]:
            ok += mq.match(rows[c["id"]], q["gold_rule"])
        else:
            ok += not ev.check_conditions(c, q["_ref_filters"])
    return ok


def bootstrap(vals, n=1000, seed=7):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None)
    rng = random.Random(seed)
    arr = np.array(vals, dtype=float)
    means = [arr[[rng.randrange(len(arr)) for _ in arr]].mean() for _ in range(n)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def run(pl, qs, gold, rows, raw_csv, record=None, label=""):
    res = []
    for q in qs:
        t = time.perf_counter()
        out = pl.retrieve(q["question"], k=K)
        ms = (time.perf_counter() - t) * 1000
        ids = [p.id for p in out.places]
        cards = [p.to_card() for p in out.places]
        r = {"qid": q["id"], "split": q["split"], "group": q["group"], "expect": q["expect"], "ids": ids,
             "reason": out.reason, "ms": ms, "n": len(ids),
             "comply": compliance(q, out, cards, rows),
             "source_ok": sum(not ev.check_source(c, raw_csv.get(c["id"])) for c in cards)}
        if q["expect"] == "answer":
            r.update(per_question(q, ids, gold))
        res.append(r)
        if record is not None:
            record.append({"config": label, **{k: v for k, v in r.items()}, "names": [p.name for p in out.places]})
    return res


def summarize(res):
    ans = [r for r in res if r["expect"] == "answer"]
    rej = [r for r in res if r["expect"] == "reject"]
    cards = sum(r["n"] for r in res)
    ans_cards = sum(r["n"] for r in ans)
    ms = sorted(r["ms"] for r in res)
    m = {
        "n_answer": len(ans), "n_reject": len(rej),
        "P@4": np.mean([r["p4"] for r in ans]),
        "카드정확도": np.mean([r["card_prec"] for r in ans if r["card_prec"] is not None]) if ans_cards else float("nan"),
        "Hit@4": np.mean([r["hit4"] for r in ans]),
        "nDCG@4": np.mean([r["ndcg4"] for r in ans]),
        "MRR": np.mean([r["mrr"] for r in ans]),
        "거절정확도": np.mean([r["n"] == 0 for r in rej]) if rej else float("nan"),
        "오거절률": np.mean([r["n"] == 0 for r in ans]),
        "조건준수율": sum(r["comply"] for r in ans) / ans_cards if ans_cards else float("nan"),
        "원본일치율": sum(r["source_ok"] for r in res) / cards if cards else float("nan"),
        "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)),
        "미판정카드": sum(r.get("unjudged", 0) for r in ans),
    }
    m["nDCG@4_CI"] = bootstrap([r["ndcg4"] for r in ans])
    m["P@4_CI"] = bootstrap([r["p4"] for r in ans])
    m["거절정확도_CI"] = bootstrap([float(r["n"] == 0) for r in rej])
    m["오거절률_CI"] = bootstrap([float(r["n"] == 0) for r in ans])
    return m


def objective(m):
    """dev 조정 목표: 정답 질문 nDCG@4 와 없는 질문 거절 정확도를 반씩."""
    return 0.5 * m["nDCG@4"] + 0.5 * m["거절정확도"]


def tune(ranker, pl_factory, dev, gold, rows, raw_csv):
    """dev 에서 하한선 격자 탐색. min_sim 후보는 dev 질문들의 '전체 1위 유사도' 분포에서 뽑는다."""
    tops = []
    base = pl_factory()
    for q in dev:
        if q["question"].strip():
            a = base.an.analyze(q["question"].strip())
            if a.text:
                tops.append(ranker.global_top(a))
    cands_min = sorted(set([-1.0] + [round(float(x), 4) for x in np.percentile(tops, [5, 10, 15, 20, 25, 30, 40])]))
    spread = float(np.std(tops)) or 0.01
    best = None
    for ms in cands_min:
        for gap in [spread * x for x in (0.5, 1, 2, 4)] + [9.0]:
            for dmin in [spread * x for x in (1, 2, 4)] + [9.0]:
                ranker.min_sim, ranker.gap, ranker.card_min = ms, gap, ms - dmin
                m = summarize(run(pl_factory(), dev, gold, rows, raw_csv))
                score = (objective(m), -m["오거절률"])
                if best is None or score > best[0]:
                    best = (score, dict(min_sim=ms, gap=gap, card_min=ms - dmin), m)
    ranker.min_sim, ranker.gap, ranker.card_min = (best[1][k] for k in ("min_sim", "gap", "card_min"))
    return best[1], best[2], tops


FMT = {"P@4": 3, "카드정확도": 3, "Hit@4": 3, "nDCG@4": 3, "MRR": 3, "거절정확도": 3, "오거절률": 3,
       "조건준수율": 3, "원본일치율": 3, "p50_ms": 1, "p95_ms": 1}


def f(v, d=3):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def ci(c):
    return "-" if c[0] is None else f"[{c[0]:.2f}, {c[1]:.2f}]"


def clear_caches(rankers):
    from bm25_tok import tokenize
    tokenize.cache_clear()
    for r in rankers.values():
        if hasattr(r, "_q"):
            r._q.clear()


def main():
    qs = [json.loads(l) for l in open(HERE / "questions.jsonl", encoding="utf-8")]
    places, an, an_raw, rankers = build()
    for q in qs:  # 조건 준수 기준: 전체 기능을 켠 분석기가 읽은 조건
        q["_ref_filters"] = {lab: val for lab, val in an.analyze(q["question"].strip()).filters.labels()} if q["question"].strip() else {}
    gold, rows, review = load_gold(qs)
    raw_csv = ev.load_raw()
    dev = [q for q in qs if q["split"] == "dev"]
    test = [q for q in qs if q["split"] == "test"]
    holdout = [q for q in qs if q["split"] == "holdout"]
    stats = json.loads((HERE / "index_stats.json").read_text(encoding="utf-8"))

    # 1) dev 조정
    tuning = {}
    e5 = rankers["e5"]
    m_e5 = summarize(run(Pipeline(places, an, an_raw, e5, METHODS[2][2]), dev, gold, rows, raw_csv))
    tuning["e5"] = {"params": dict(min_sim=e5.min_sim, gap=e5.gap, card_min=e5.card_min), "dev": m_e5, "note": "서비스 값 그대로"}
    ko = rankers["ko"]
    p, m_ko, tops_ko = tune(ko, lambda: Pipeline(places, an, an_raw, ko, METHODS[3][2]), dev, gold, rows, raw_csv)
    tuning["ko"] = {"params": p, "dev": m_ko, "note": "dev 격자 탐색", "dev_top_sims": [round(min(tops_ko), 3), round(max(tops_ko), 3)]}
    print("tuning", {k: v["params"] for k, v in tuning.items()})

    # 2) 측정
    rows_out, record = [], []
    for kind, confs in (("method", METHODS), ("ablation", ABLATIONS)):
        for label, key, flags in confs:
            pl = Pipeline(places, an, an_raw, rankers[key], flags)
            pl.retrieve("워밍업 질문")
            for split, qset in (("dev", dev), ("test", test), ("holdout", holdout)):
                clear_caches(rankers)  # 앞 설정이 만든 질문 임베딩·토큰 캐시를 지워 응답 시간을 공정하게 잰다
                m = summarize(run(pl, qset, gold, rows, raw_csv, record if split != "dev" else None, label))
                rows_out.append({"kind": kind, "config": label, "split": split, **m})
                print(kind, label, split, f(m["nDCG@4"]), f(m["거절정확도"]), f(m["오거절률"]), "미판정", m["미판정카드"])

    # 3) 저장
    with open(HERE / "results.csv", "w", encoding="utf-8-sig", newline="") as fp:
        cols = ["kind", "config", "split", "n_answer", "n_reject", *FMT, "미판정카드", "nDCG@4_CI", "P@4_CI", "거절정확도_CI", "오거절률_CI"]
        w = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else (ci(v) if isinstance(v, tuple) else v)) for k, v in r.items()})
    with open(HERE / "runs.jsonl", "w", encoding="utf-8", newline="\n") as fp:
        for r in record:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_md(rows_out, tuning, stats, review, qs, record)
    charts(rows_out, stats)


def before_after(now_test, now_hold, qs):
    """수정 전(before_fix/results.csv) / 수정 후 test 비교 표와 holdout 표."""
    path = HERE / "before_fix/results.csv"
    L = ["## 0. 서비스 약점 4가지 수정 전/후 (test)", "",
         "> 주의: 이번 수정(기호만 있는 입력 거절, 종류 밖 정답 찾기, 한 글자 낱말, 데이터에 없는 주제 거절)은 **test 셋에서 발견한 실패를 보고** 고쳤다. "
         "그래서 아래 test 수치의 개선 폭에는 test 에 맞춘 효과가 섞여 있다. 같은 유형의 새 질문 14개(holdout)로 잰 값을 따로 함께 본다.", ""]
    if path.exists():
        before = {r["config"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["kind"] == "method" and r["split"] == "test"}
        L += ["| 방식 | nDCG@4 전→후 | P@4 전→후 | 거절 정확도 전→후 | 오거절률 전→후 | 조건 준수 전→후 | p50 ms 전→후 |",
              "|---|---|---|---|---|---|---|"]
        for r in now_test:
            b = before.get(r["config"])
            if not b:
                continue
            cell = lambda k, d=3: f"{float(b[k]):.{d}f} → {r[k]:.{d}f}"
            L.append(f"| {r['config']} | {cell('nDCG@4')} | {cell('P@4')} | {cell('거절정확도')} | {cell('오거절률')} | "
                     f"{cell('조건준수율')} | {cell('p50_ms', 1)} |")
        L.append("")
    nh = [q for q in qs if q["split"] == "holdout"]
    if now_hold:
        L += [f"### holdout {len(nh)}문항 (수정 뒤 새로 만든 같은 유형 질문: 거절 대상 {sum(q['expect'] == 'reject' for q in nh)}개, "
              f"정답 있는 질문 {sum(q['expect'] == 'answer' for q in nh)}개, 판정은 모두 needs_review)", "",
              "| 방식 | nDCG@4 | P@4 | 거절 정확도 | 오거절률 |", "|---|---|---|---|---|"]
        for r in now_hold:
            L.append(f"| {r['config']} | {f(r['nDCG@4'])} | {f(r['P@4'])} | {f(r['거절정확도'])} | {f(r['오거절률'])} |")
        hb = HERE / "before_fix/holdout_before.json"
        if hb.exists():
            b = json.loads(hb.read_text(encoding="utf-8"))
            now = next((r for r in now_hold if r["config"] == "③ 벡터 e5-small (서비스)"), None)
            if now:
                L += ["", f"- 같은 holdout 을 **수정 전 코드**(③ e5)로 재면: nDCG@4 {b['nDCG@4']:.3f} → {now['nDCG@4']:.3f}, "
                      f"P@4 {b['P@4']:.3f} → {now['P@4']:.3f}, 거절 정확도 {b['거절정확도']:.3f} → {now['거절정확도']:.3f}, "
                      f"오거절률 {b['오거절률']:.3f} → {now['오거절률']:.3f} "
                      f"(수정 전 결과의 판정 없는 카드 {b['미판정카드(0점 처리)']}장은 0점 처리, holdout_before.py)"]
        L += ["", "- holdout 은 문항이 14개뿐이라 경향을 보는 참고값이다 (신뢰구간은 results.csv).", ""]
    return L


def write_md(rows_out, tuning, stats, review, qs, record):
    T = lambda kind, split: [r for r in rows_out if r["kind"] == kind and r["split"] == split]
    size = {"① 키워드 조건 검색": "-", "② BM25": "-", "③ 벡터 e5-small (서비스)": f"{stats['e5_size_mb']}MB",
            "④ 벡터 ko-sroberta": f"{stats['ko_size_mb']}MB", "⑤ 하이브리드 BM25+e5 (RRF)": f"{stats['e5_size_mb']}MB"}
    build_s = {"① 키워드 조건 검색": "0", "② BM25": stats["bm25_build_s"], "③ 벡터 e5-small (서비스)": stats["e5_build_s"],
               "④ 벡터 ko-sroberta": stats["ko_build_s"], "⑤ 하이브리드 BM25+e5 (RRF)": round(stats["bm25_build_s"] + stats["e5_build_s"], 2)}
    from collections import Counter
    comp = Counter((q["split"], q["group"]) for q in qs)
    L = ["# 서울시 안내도우미 검색 방식 비교", "",
         f"- 평가셋 {len(qs)}문항: dev {sum(1 for q in qs if q['split'] == 'dev')} / test {sum(1 for q in qs if q['split'] == 'test')}. "
         f"test 구성: 일반 {comp[('test', 'general')]}, 조건 {comp[('test', 'condition')]}, 없는 것 {comp[('test', 'ood')]}, 이상한 입력 {comp[('test', 'weird')]}",
         "- 하한선 등 조정은 dev 로만, 아래 수치는 모두 **test** 기준. 괄호는 부트스트랩 95% 신뢰구간(질문 1000회 재표집).",
         f"- 정답: 조건 질문은 원본 CSV 규칙, 그 밖은 pooling(모든 설정 상위 4개 합집합) 후 0/1/2 판정. 검토 필요 표시 {review}건(qrels.jsonl 의 needs_review).",
         "- k=4, 모든 방식에 서비스와 같은 질문 분석·조건 필터·'없음' 판정 층을 똑같이 얹음. 응답 시간은 서버 없이 검색 함수만(모델 미리 로딩).",
         ""]
    L += before_after(T("method", "test"), T("method", "holdout"), qs)
    L += ["## 1. 방식 비교 (test)", "",
         "| 방식 | nDCG@4 | P@4 | 카드 정확도 | Hit@4 | MRR | 거절 정확도 | 오거절률 | 조건 준수 | 원본 일치 | p50 ms | p95 ms | 인덱스 생성 s | 모델 크기 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T("method", "test"):
        L.append(f"| {r['config']} | {f(r['nDCG@4'])} {ci(r['nDCG@4_CI'])} | {f(r['P@4'])} | {f(r['카드정확도'])} | {f(r['Hit@4'])} | {f(r['MRR'])} | "
                 f"{f(r['거절정확도'])} {ci(r['거절정확도_CI'])} | {f(r['오거절률'])} {ci(r['오거절률_CI'])} | {f(r['조건준수율'])} | {f(r['원본일치율'])} | "
                 f"{f(r['p50_ms'], 1)} | {f(r['p95_ms'], 1)} | {build_s[r['config']]} | {size[r['config']]} |")
    L += ["", "## 2. 기능 하나씩 끄기 (③ e5 기준, test)", "",
          "| 설정 | nDCG@4 | P@4 | 카드 정확도 | 거절 정확도 | 오거절률 | 조건 준수 |", "|---|---|---|---|---|---|---|"]
    for r in T("ablation", "test"):
        L.append(f"| {r['config']} | {f(r['nDCG@4'])} {ci(r['nDCG@4_CI'])} | {f(r['P@4'])} | {f(r['카드정확도'])} | "
                 f"{f(r['거절정확도'])} | {f(r['오거절률'])} | {f(r['조건준수율'])} |")
    L += ["", "## 3. dev 결과 (조정에 쓴 셋, 참고용)", "",
          "| 설정 | nDCG@4 | 거절 정확도 | 오거절률 |", "|---|---|---|---|"]
    for r in T("method", "dev") + T("ablation", "dev"):
        L.append(f"| {r['config']} | {f(r['nDCG@4'])} | {f(r['거절정확도'])} | {f(r['오거절률'])} |")
    L += ["", "## 4. 하한선 (dev 로 정함)", ""]
    for k, v in tuning.items():
        p = v["params"]
        L.append(f"- {k}: min_sim={p['min_sim']:.4f}, gap={p['gap']:.4f}, card_min={p['card_min']:.4f} ({v['note']}"
                 + (f", dev 질문 전체 1위 유사도 범위 {v['dev_top_sims']}" if 'dev_top_sims' in v else "") + ")")
    L += ["- BM25·키워드 방식은 점수 척도가 질문마다 달라 유사도 하한선을 걸지 않았다('없음' 판정은 공통 층만).",
          "", "## 5. 그래프", "", "![nDCG](chart_ndcg.png)", "![거절](chart_reject.png)", "![응답시간](chart_latency.png)", ""]
    # 짝지은 부트스트랩: 같은 질문에서 두 방식의 nDCG@4 차이
    nd = {}
    for r in record:
        if r["expect"] == "answer" and r["split"] == "test":
            nd.setdefault(r["config"], {})[r["qid"]] = r["ndcg4"]
    L += ["## 5-1. 방식 간 nDCG@4 차이 (test, 같은 질문끼리 짝지은 부트스트랩 95% 구간)", ""]
    for x, y in [("⑤ 하이브리드 BM25+e5 (RRF)", "③ 벡터 e5-small (서비스)"), ("③ 벡터 e5-small (서비스)", "② BM25"),
                 ("③ 벡터 e5-small (서비스)", "④ 벡터 ko-sroberta"), ("② BM25", "① 키워드 조건 검색"),
                 ("③ 전체 (기준)", "조건 필터 끔")]:
        if x in nd and y in nd:
            d = [nd[x][k] - nd[y][k] for k in nd[x]]
            lo, hi = bootstrap(d)
            sig = "차이 있음" if lo > 0 or hi < 0 else "구간이 0을 포함(차이 불확실)"
            L.append(f"- {x} − {y}: {np.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] → {sig}")
    L.append("")
    qmap = {q["id"]: q for q in qs}
    L += ["## 6. 틀린 사례 (test, ③ e5 기준)", ""]
    for r in record:
        if r["config"] != "③ 벡터 e5-small (서비스)" or r["split"] != "test":
            continue
        q = qmap[r["qid"]]
        if r["expect"] == "reject" and r["n"] > 0:
            L.append(f"- 거절 실패: ‘{q['question']}’ → {', '.join(r['names'][:3])} 등 {r['n']}곳을 보여 줌")
        elif r["expect"] == "answer" and r["n"] == 0:
            L.append(f"- 오거절: ‘{q['question']}’ → 이유 {r['reason']}")
        elif r["expect"] == "answer" and r.get("ndcg4", 1) < 0.3:
            L.append(f"- 낮은 순위 품질(nDCG@4 {r['ndcg4']:.2f}): ‘{q['question']}’ → {', '.join(r['names'][:3])}")
    L += ["", "## 7. 해석할 때 주의할 점", "",
          "- test 80문항이라 신뢰구간이 넓다. 특히 거절 정확도는 거절 대상이 16문항뿐이라 구간이 [0.4~0.9] 수준이고, 방식끼리 차이가 통계적으로 뚜렷하다고 말하기 어렵다.",
          "- 정답 판정은 한 사람(1차는 Claude)이 했다. needs_review 표시된 판정은 사람이 다시 보는 것이 좋다.",
          "- pooling 은 비교한 설정들이 찾은 장소만 판정하므로, 어느 설정도 못 찾은 정답은 대부분 빠져 있다(nDCG 의 이상값이 실제보다 낮게 잡힐 수 있음).",
          "- 조건 질문 정답은 원본 CSV 값으로 정한 규칙이라, 데이터 자체의 오류(좌표·휴관일 표기)는 그대로 정답에 들어간다.",
          "- 모든 방식이 같은 조건 필터와 '없음' 판정 층을 쓰므로, 방식 간 차이는 '순위 매기기'와 '벡터 하한선' 차이만 반영한다.",
          "- e5 하한선은 서비스 값(기존 30문항으로 정함, 모두 dev 에 포함)을 그대로 썼고, ko-sroberta 는 dev 격자 탐색으로 정했다.",
          ""]
    (HERE / "results.md").write_text("\n".join(L), encoding="utf-8", newline="\n")


def charts(rows_out, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    test = [r for r in rows_out if r["kind"] == "method" and r["split"] == "test"]
    names = [r["config"] for r in test]
    color = ["#9aa5b1", "#9aa5b1", "#0052a4", "#6f8fc6", "#ef7c1c"]

    def bar(ax, vals, cis, title):
        x = np.arange(len(vals))
        err = np.array([[v - c[0] if c[0] is not None else 0 for v, c in zip(vals, cis)],
                        [c[1] - v if c[1] is not None else 0 for v, c in zip(vals, cis)]])
        ax.bar(x, vals, color=color, yerr=err, capsize=4)
        ax.set_xticks(x, names, rotation=15, ha="right", fontsize=9)
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        for i, v in enumerate(vals):
            ax.text(i + 0.12, v + 0.015, f"{v:.2f}", ha="left", fontsize=10, fontweight="bold")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bar(ax, [r["nDCG@4"] for r in test], [r["nDCG@4_CI"] for r in test], "방식별 nDCG@4 (test, 95% 신뢰구간)")
    fig.tight_layout(); fig.savefig(HERE / "chart_ndcg.png", dpi=150); plt.close(fig)

    # 거절 정확도 / 오거절률: 방식 5개 + 기능 끄기 5개를 나란히
    ab = [r for r in rows_out if r["kind"] == "ablation" and r["split"] == "test" and r["config"] != "③ 전체 (기준)"]
    allr = test + ab
    labels = [r["config"] if r["kind"] == "method" else "③ " + r["config"] for r in allr]
    y = np.arange(len(allr))[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.barh(y + 0.2, [r["거절정확도"] for r in allr], 0.4, color="#0052a4", label="거절 정확도 (없는 질문에 '없음', 높을수록 좋음)")
    ax.barh(y - 0.2, [r["오거절률"] for r in allr], 0.4, color="#ef7c1c", label="오거절률 (정답 있는 질문을 막음, 낮을수록 좋음)")
    for yy, r in zip(y, allr):
        ax.text(r["거절정확도"] + 0.01, yy + 0.2, f"{r['거절정확도']:.2f}", va="center", fontsize=9)
        ax.text(r["오거절률"] + 0.01, yy - 0.2, f"{r['오거절률']:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    ax.axhline(len(ab) - 0.5, color="#999", lw=0.8, ls="--")
    ax.set_xlim(0, 1.05)
    ax.set_title("거절 정확도 vs 오거절률 (test, 위: 방식 비교 / 아래: ③에서 기능 하나씩 끔)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(HERE / "chart_reject.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(test))
    ax.bar(x - 0.2, [r["p50_ms"] for r in test], 0.4, label="p50", color="#6f8fc6")
    ax.bar(x + 0.2, [r["p95_ms"] for r in test], 0.4, label="p95", color="#0052a4")
    ax.set_xticks(x, names, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("ms (검색 함수만)")
    ax.set_title("질문 1개 응답 시간 (test)")
    ax.legend()
    fig.tight_layout(); fig.savefig(HERE / "chart_latency.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
