"""수정 전 서비스 코드(before_fix/app_snapshot)로 holdout 을 재서, 수정 전/후 holdout 비교에 쓴다 -> before_fix/holdout_before.json

실행 (프로젝트 루트):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/bench/holdout_before.py

before_fix/app_snapshot 에는 수정 전 app/retriever.py, app/vector_retriever.py 를 그대로 두었다.
(③ e5 서비스 방식만 잰다. 판정 없는 카드는 0점으로 센다.)
"""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def ndcg(grades, ideal):
    d = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    i = sum((2 ** g - 1) / math.log2(k + 2) for k, g in enumerate(sorted(ideal, reverse=True)[:4]))
    return d / i if i else 0.0


def main():
    tmp = Path(tempfile.mkdtemp())
    pkg = tmp / "app_old"
    pkg.mkdir()
    for f in ("__init__.py", "embedding.py", "places.py"):
        shutil.copy(ROOT / "app" / f, pkg / f)
    for f in ("retriever.py", "vector_retriever.py"):
        shutil.copy(HERE / "before_fix/app_snapshot" / f, pkg / f)
    for f in ("places.py", "vector_retriever.py"):  # 데이터 경로를 프로젝트로 고정
        p = pkg / f
        p.write_text(p.read_text(encoding="utf-8").replace(
            "ROOT = Path(__file__).resolve().parent.parent", f"ROOT = Path(r'{ROOT}')"), encoding="utf-8")
    sys.path.insert(0, str(tmp))
    from app_old.places import load_places
    from app_old.vector_retriever import VectorRetriever

    v = VectorRetriever(load_places())
    qs = [json.loads(l) for l in open(HERE / "questions.jsonl", encoding="utf-8")]
    qs = [q for q in qs if q["split"] == "holdout"]
    gold = {}
    for l in open(HERE / "qrels.jsonl", encoding="utf-8"):
        j = json.loads(l)
        gold.setdefault(j["qid"], {})[j["pid"]] = j["grade"]
    rej, nd, p4, fr, unj, rows = [], [], [], [], 0, []
    for q in qs:
        r = v.retrieve(q["question"].strip() or " ")
        ids = [p.id for p in r.places]
        rows.append({"qid": q["id"], "question": q["question"], "reason": r.reason, "names": [p.name for p in r.places]})
        if q["expect"] == "reject":
            rej.append(len(ids) == 0)
        else:
            g = gold.get(q["id"], {})
            unj += sum(i not in g for i in ids)
            gr = [g.get(i, 0) for i in ids]
            nd.append(ndcg(gr, [x for x in g.values() if x > 0]))
            p4.append(sum(x >= 1 for x in gr) / 4)
            fr.append(len(ids) == 0)
    out = {"config": "③ 벡터 e5-small (서비스), 수정 전 코드", "nDCG@4": sum(nd) / len(nd), "P@4": sum(p4) / len(p4),
           "거절정확도": sum(rej) / len(rej), "오거절률": sum(fr) / len(fr), "미판정카드(0점 처리)": unj, "runs": rows}
    (HERE / "before_fix/holdout_before.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k != "runs"})


if __name__ == "__main__":
    main()
