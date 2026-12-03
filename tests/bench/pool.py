"""pooling: 모든 설정의 상위 결과를 모아 판정할 후보를 만든다 -> tests/bench/pool.json

- 규칙 정답(gold_rule)이 있는 질문과 expect=reject 질문은 판정이 필요 없어 뺀다.
- 하한선을 끈 상태로 상위 DEPTH 개를 모은다 (하한선은 카드를 빼기만 하므로 켠 상태의 결과도 대부분 포함된다.
  앞 카드가 빠져 5위 이하가 올라온 경우는 bench.py 가 미판정으로 세고, 그런 카드는 따로 추가 판정한다).
"""
import json
from dataclasses import replace
from pathlib import Path

from configs import ABLATIONS, METHODS
from pipeline import Pipeline, build

HERE = Path(__file__).resolve().parent
DEPTH = 4


def main():
    places, an, an_raw, rankers = build()
    qs = [json.loads(l) for l in open(HERE / "questions.jsonl", encoding="utf-8")]
    need = [q for q in qs if q["expect"] == "answer" and not q["gold_rule"]]
    pool = {q["id"]: [] for q in need}
    for label, key, flags in METHODS + ABLATIONS:
        pl = Pipeline(places, an, an_raw, rankers[key], replace(flags, threshold=False))
        for q in need:
            for p in pl.retrieve(q["question"], k=DEPTH).places:
                if p.id not in pool[q["id"]]:
                    pool[q["id"]].append(p.id)
    (HERE / "pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(need), "문항, 후보", sum(map(len, pool.values())))


if __name__ == "__main__":
    main()
