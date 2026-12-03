"""LLM 설명 측정 -> tests/llm_eval.md, tests/llm_eval.json

실행 (프로젝트 루트, Ollama 가 켜져 있어야 함):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/llm_eval.py

1) RAG 설명 품질: tests/eval_chat.py 30문항 + 벤치 test 일반 질문 20개에 대해 검색 -> LLM 설명을 만들고
   근거 검사 통과율(빼낸 문장이 없는 비율), 폴백율(설명을 못 쓰고 규칙 문장으로 돌아간 비율), 응답 시간 p50/p95 를 잰다.
2) 사실 정확도 비교: 요금·운영시간·휴관일이 모두 채워진 장소 10곳에 대해 "○○ 입장료, 운영시간, 휴관일 알려줘"를
   (a) 검색 없이 같은 LLM 에 질문만 준 경우 (b) 검색 카드(RAG)를 준 경우로 나눠 묻고,
   답에 나온 금액·시각·요일을 places.csv 값과 규칙으로 대조한다.
"""
import csv
import importlib.util
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import llm  # noqa: E402
from app.places import load_places, strip_html  # noqa: E402
from app.vector_retriever import VectorRetriever  # noqa: E402

OUT_MD = ROOT / "tests/llm_eval.md"
OUT_JSON = ROOT / "tests/llm_eval.json"
DAYS = "월화수목금토일"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))] if xs else 0


# ---------------- 사실 대조 ----------------
def money(s):
    """'3,000원', '1만 원' -> {3000, 10000}"""
    out = set()
    for m in re.finditer(r"(\d[\d,]*)\s*(만)?\s*원", s or ""):
        v = int(m.group(1).replace(",", ""))
        out.add(v * 10000 if m.group(2) else v)
    return out


def times(s):
    """'10:30', '오전 10시 30분', '오후 6시' -> {'10:30', '18:00'}"""
    s = s or ""
    out = {f"{int(h):02d}:{m}" for h, m in re.findall(r"(\d{1,2})\s*:\s*(\d{2})", s)}
    for ampm, h, m in re.findall(r"(오전|오후|낮|밤|저녁)?\s*(\d{1,2})\s*시(?!간)\s*(?:(\d{1,2})\s*분|반)?", s):
        h = int(h)
        if ampm in ("오후", "밤", "저녁") and h < 12:
            h += 12
        mm = m if m else ("30" if re.search(rf"{h % 12 if h > 12 else h}\s*시\s*반", s) else "00")
        out.add(f"{h:02d}:{int(mm):02d}")
    return out


def weekdays_near_closed(s):
    """'휴관/휴무/쉬' 가 나오는 문장 안의 요일들."""
    out = set()
    for sent in re.split(r"[.\n]", s or ""):
        if re.search(r"휴관|휴무|쉬|문을 닫", sent):
            out |= {d for d in DAYS if f"{d}요일" in sent}
    return out


def judge(field, answer, truth):
    """맞음 / 틀림 / 언급 없음"""
    if field == "요금":
        free = truth.replace(" ", "") in {"0", "무료", "없음"} or truth.replace(" ", "").startswith("무료")
        got = money(answer)
        if free:
            return "맞음" if ("무료" in answer and not got) else ("틀림" if got else "언급 없음")
        tv = money(truth) | {int(x.replace(",", "")) for x in re.findall(r"\d[\d,]{2,}", truth)}
        if not got:
            return "언급 없음"
        return "맞음" if got <= tv else "틀림"
    if field == "운영시간":
        got, tv = times(answer), times(truth)
        if not got:
            return "언급 없음"
        return "맞음" if got <= tv else "틀림"
    if field == "휴관일":
        got = weekdays_near_closed(answer)
        tv = {d for d in DAYS if f"{d}요일" in truth or re.search(rf"(^|[,\s·/]){d}(,|$|\s|/)", truth)}
        if not got:
            return "언급 없음"
        return "맞음" if got <= tv else "틀림"


NO_RAG_SYSTEM = "당신은 서울 관광 안내원입니다. 한국어로 짧게 답하세요."


def rejudge():
    """llm_eval.json 에 저장된 답으로 사실 대조만 다시 한다 (LLM 을 다시 부르지 않음)."""
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    for f in d["facts"]:
        f["judge_no_rag"] = {k: judge(k, f["no_rag"], v) for k, v in f["truth"].items()}
        f["judge_rag"] = {k: judge(k, f["rag"], v) for k, v in f["truth"].items()}
    return d


def main():
    if "--rejudge" in sys.argv:
        d = rejudge()
        write_md(d["rag_quality"], d["facts"], None)
        OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        print("다시 채점:", OUT_MD)
        return
    places = load_places()
    names = sorted({p.name for p in places if len(p.name) >= 3}, key=len, reverse=True)
    v = VectorRetriever(places)
    ev = _load("ev", ROOT / "tests/eval_chat.py")
    llm.complete("한 단어로 답하세요.", "안녕")  # 모델 올리기 (측정에서 제외)

    # ---- 1) RAG 설명 품질 ----
    qs = [q for _, q in ev.QUESTIONS if q.strip()]
    bench_q = [json.loads(l) for l in open(ROOT / "tests/bench/questions.jsonl", encoding="utf-8")]
    qs += [q["question"] for q in bench_q if q["split"] == "test" and q["group"] == "general"][:20]
    rows = []
    for q in qs:
        r = v.retrieve(q)
        if not r.places:
            rows.append({"question": q, "cards": 0})
            continue
        res = llm.explain(q, r.places, [x for _, x in r.filters.labels()], r.notes, names)
        gc = res.grounded_check or {}
        rows.append({"question": q, "cards": len(r.places), "llm_used": res.llm_used, "ms": res.ms, "error": res.error,
                     "removed": gc.get("removed", []), "sentences": gc.get("sentences", 0), "text": res.text,
                     "raw": gc.get("raw", "")})
        print(f"{q[:24]!r:30} llm={res.llm_used} {res.ms}ms 뺀문장={len(gc.get('removed', []))}")
    # ---- 2) 사실 정확도: RAG 없음 vs 있음 ----
    cand = [p for p in places if p.category in ("박물관", "전시") and money(p.fee) and times(strip_html(p.hours))
            and any(f"{d}요일" in p.closed_days for d in DAYS)]
    cand.sort(key=lambda p: -len(p.description))
    facts = []
    for p in cand:
        if len(facts) >= 10:
            break
        q = f"{p.name} 입장료, 운영시간, 휴관일 알려줘"
        r = v.retrieve(q)
        if not r.places or r.places[0].id != p.id:  # 검색이 그 장소를 1위로 못 찾으면 비교에서 뺀다
            continue
        truth = {"요금": p.fee, "운영시간": strip_html(p.hours), "휴관일": p.closed_days}
        t = time.perf_counter()
        try:
            no_rag = llm.complete(NO_RAG_SYSTEM, q)
        except Exception as e:
            no_rag = f"(오류 {e})"
        no_ms = int((time.perf_counter() - t) * 1000)
        rag = llm.explain(q, r.places, [x for _, x in r.filters.labels()], r.notes, names)
        rag_text = rag.text if rag.llm_used else ""
        row = {"place": p.name, "truth": truth, "no_rag": no_rag, "rag": rag_text, "no_rag_ms": no_ms, "rag_ms": rag.ms,
               "judge_no_rag": {f: judge(f, no_rag, truth[f]) for f in truth},
               "judge_rag": {f: judge(f, rag_text, truth[f]) for f in truth}}
        facts.append(row)
        print(p.name, row["judge_no_rag"], row["judge_rag"])

    OUT_JSON.write_text(json.dumps({"rag_quality": rows, "facts": facts}, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(rows, facts, len(qs))


def write_md(rows, facts, nq):
    called = [x for x in rows if x["cards"]]
    passed = [x for x in called if x.get("llm_used") and not x["removed"]]
    used = [x for x in called if x.get("llm_used")]
    ms = [x["ms"] for x in called if x.get("ms")]
    removed_total = sum(len(x["removed"]) for x in called)
    sent_total = sum(x["sentences"] for x in called)
    qs = [x["question"] for x in rows]
    ev = _load("ev", ROOT / "tests/eval_chat.py")

    def tally(key):
        c = {"맞음": 0, "틀림": 0, "언급 없음": 0}
        for f in facts:
            for v_ in f[key].values():
                c[v_] += 1
        said = c["맞음"] + c["틀림"]
        return c, (c["맞음"] / said if said else 0), (c["틀림"] / (said + c["언급 없음"]) if facts else 0)

    c_no, acc_no, wrong_no = tally("judge_no_rag")
    c_rag, acc_rag, wrong_rag = tally("judge_rag")

    L = ["# LLM 설명 측정", "",
         f"- 모델: {llm.PROVIDER} / {llm.MODEL} (temperature 0.2, 최대 400토큰), GPU: 로컬 Ollama",
         "- 설명은 검색된 카드(최대 4장)만 근거로 쓰게 하고, 출력은 규칙 기반 근거 검사(카드 밖 장소명, 카드에 없는 숫자, 없는 번호 [n])를 거친다.",
         "- 측정 중 같은 GPU(RTX 4070 Ti 12GB)에서 다른 프로그램(게임)이 GPU 를 93% 쓰고 있어, LLM 생성 속도가 평소(약 40토큰/초)보다 크게 느린 구간이 있었다. 응답 시간과 타임아웃 폴백은 이 영향을 받은 값이다.",
         "", "## 1. RAG 설명 품질", "",
         f"- 질문 {len(qs)}개 (eval_chat 30문항 중 공백 제외 {len([q for _, q in ev.QUESTIONS if q.strip()])}개 + 벤치 test 일반 질문 20개), 카드가 있어 LLM 을 부른 질문 {len(called)}개",
         f"- 근거 검사 통과율(뺀 문장 0개): **{len(passed)}/{len(called)} = {len(passed) / len(called):.1%}**" if called else "",
         f"- 문장 단위로 뺀 비율: {removed_total}/{sent_total} = {removed_total / sent_total:.1%}" if sent_total else "",
         f"- 폴백율(설명 못 씀 → 규칙 문장만): **{len(called) - len(used)}/{len(called)} = {(len(called) - len(used)) / len(called):.1%}**" if called else "",
         f"- LLM 응답 시간: p50 **{pct(ms, 50) / 1000:.1f}초**, p95 **{pct(ms, 95) / 1000:.1f}초** (검색 시간 제외, 모델은 미리 올린 상태)",
         "", "### 빼낸 문장 예시", ""]
    ex = [(x["question"], r_) for x in called for r_ in x["removed"]][:8]
    L += [f"- ‘{q}’: “{r_['sentence'][:80]}” → {', '.join(r_['why'])}" for q, r_ in ex] or ["- 없음"]
    L += ["", "## 2. 사실 정확도: 검색 없이 LLM 만 vs RAG", "",
          f"- 요금·운영시간·휴관일이 모두 채워진 박물관·전시 {len(facts)}곳, 질문 “○○ 입장료, 운영시간, 휴관일 알려줘”. 필드 {len(facts) * 3}개.",
          "- 답에 나온 금액(원)·시각(시:분, n시)·휴관 요일을 places.csv 값과 규칙으로 대조. ‘맞음’은 답에 나온 값이 모두 원본에 있는 경우.", "",
          "| 방식 | 맞음 | 틀림 | 언급 없음 | 말한 것 중 정확도 | 전체 필드 중 틀린 비율 |", "|---|---|---|---|---|---|",
          f"| LLM 만 (검색 없음) | {c_no['맞음']} | {c_no['틀림']} | {c_no['언급 없음']} | {acc_no:.1%} | {wrong_no:.1%} |",
          f"| RAG (검색 카드 + 근거 검사) | {c_rag['맞음']} | {c_rag['틀림']} | {c_rag['언급 없음']} | {acc_rag:.1%} | {wrong_rag:.1%} |",
          "", "### 장소별", "", "| 장소 | LLM 만 (요금/시간/휴관) | RAG (요금/시간/휴관) |", "|---|---|---|"]
    for f in facts:
        a = " / ".join(f["judge_no_rag"].values())
        b = " / ".join(f["judge_rag"].values())
        L.append(f"| {f['place']} | {a} | {b} |")
    L += ["", "## 3. 한계", "",
          "- 근거 검사는 장소 이름·숫자·번호만 규칙으로 본다. ‘밤에 조명이 아름답다’처럼 숫자 없는 서술형 주장은 잡지 못한다.",
          "- 사실 대조는 금액·시각·요일만 자동으로 본다. 표현이 다른 경우(‘오전 10시’ vs ‘10:00’)는 시각으로 맞춰 보지만, 모든 표현을 다루지는 못한다.",
          "- 표본이 작다(설명 품질 50문항, 사실 비교 10곳).", ""]
    OUT_MD.write_text("\n".join(x for x in L if x is not None), encoding="utf-8", newline="\n")
    print("저장:", OUT_MD)


if __name__ == "__main__":
    main()
