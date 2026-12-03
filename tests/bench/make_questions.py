"""평가셋 120문항 만들기 -> tests/bench/questions.jsonl

구성 (전체 120 = dev 40 + test 80)
- general   48 (40%): 자연어 추천 질문. 정답은 pooling 후 사람 판정(qrels.jsonl)
- condition 36 (30%): 조건 조합 질문. places.csv 에서 템플릿으로 자동 생성하고 정답은 규칙(gold_rule)으로 정함
- ood       24 (20%): 데이터에 없는 것. expect=reject (단, 실제로는 데이터에 관련 장소가 있는 경계 사례는 expect=answer)
- weird     12 (10%): 빈 입력·의미 없는 입력(expect=reject), 영어·오타·긴 문장(expect=answer)
기존 tests/eval_chat.py 30문항은 모두 dev 에 넣는다.

필드: id, split, group, question, expect(answer|reject), gold_rule(규칙 정답일 때), note
"""
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/bench/questions.jsonl"

CATWORD = {"박물관": "박물관", "미술관": "전시", "도서관": "도서관", "공원": "공원", "시장": "시장", "공연장": "공연", "문화유산": "문화유산"}
INDOOR = ["박물관", "전시", "도서관", "공연", "문화시설"]

# ---- 기존 30문항 (eval_chat.py) ----
OLD = [
    ("general", "한강 근처 산책하기 좋은 공원", "answer", None),
    ("general", "데이트하기 좋은 성수동 거리", "answer", None),
    ("condition", "용산구 박물관", "answer", {"district": "용산구", "categories": ["박물관"]}),
    ("condition", "강남구 공연장", "answer", {"district": "강남구", "categories": ["공연"]}),
    ("condition", "중구 전통시장", "answer", {"district": "중구", "categories": ["시장"]}),
    ("condition", "노원구 도서관", "answer", {"district": "노원구", "categories": ["도서관"]}),
    ("general", "서울 야경 명소", "answer", None),
    ("general", "역사 공부할 수 있는 곳", "answer", None),
    ("general", "조용히 책 읽을 수 있는 곳", "answer", None),
    ("general", "아이랑 체험할 수 있는 박물관", "answer", None),
    ("condition", "송파구 무료 전시", "answer", {"district": "송파구", "categories": ["전시"], "free": True}),
    ("condition", "홍대입구역 근처 공연장", "answer", {"station": "홍대입구역", "categories": ["공연"]}),
    ("condition", "월요일에 여는 박물관", "answer", {"categories": ["박물관"], "open_on": "월"}),
    ("condition", "서대문구 무료 박물관 역에서 가까운 곳", "answer",
     {"district": "서대문구", "categories": ["박물관"], "free": True, "max_m": 500}),
    ("condition", "비 오는 날 강남 실내", "answer", {"district": "강남구", "categories": INDOOR}),
    ("condition", "동대문구 시장 역 근처", "answer", {"district": "동대문구", "categories": ["시장"], "max_m": 500}),
    ("condition", "종로구 문화유산", "answer", {"district": "종로구", "categories": ["문화유산"]}),
    ("condition", "금요일에 여는 도서관", "answer", {"categories": ["도서관"], "open_on": "금"}),
    ("ood", "부산 해운대 맛집", "reject", None),
    ("ood", "강남구 스키장", "reject", None),
    ("ood", "에펠탑 입장료", "answer", None),       # 파리근린공원에 '모형 에펠탑'이 있음 (경계 사례)
    ("ood", "서울 디즈니랜드", "reject", None),
    ("ood", "롯데월드 운영시간", "answer", None),   # 롯데월드 관련 공연장 데이터가 있음 (경계 사례)
    ("ood", "종로구 수영장", "answer", None),       # 종로구민회관 등 설명에 수영장이 있음 (경계 사례)
    ("ood", "24시간 여는 박물관", "reject", None),  # 24시간 여는 박물관은 데이터에 없음
    ("ood", "입장료 10만원 넘는 곳", "reject", None),
    ("weird", " ", "reject", None),
    ("weird", "museum in Jongno", "answer", {"district": "종로구", "categories": ["박물관"]}),
    ("weird", "종노구 박물괌", "answer", {"district": "종로구", "categories": ["박물관"]}),
    ("weird", None, "answer", None),  # 긴 문장: eval_chat.LONG
]

GENERAL_DEV = ["한옥 구경할 만한 곳", "순대 맛집 골목", "아이랑 갈 만한 넓은 공원", "남산 산책로"]
GENERAL_TEST = [
    "북촌 한옥마을", "인사동 전통찻집", "어린이 과학관", "미술관 데이트", "남산타워 전망", "서울숲 산책",
    "청계천 산책", "한강 자전거 타기 좋은 곳", "조선 왕릉", "독립운동 역사 기념관", "전쟁 관련 박물관",
    "현대미술 전시", "사진 전시 갤러리", "클래식 공연장", "뮤지컬 공연장", "소극장 연극", "어린이 도서관",
    "벼룩시장 구경", "수산시장", "한약재 시장", "먹자골목", "카페 거리", "조선시대 궁궐", "한양도성 성곽길 산책",
    "분수 쇼 보러 갈 곳", "전통 공예 체험", "도자기 전시", "근대 건축물", "옛날 목욕탕이나 이발소 같은 생활 유산",
    "오래된 노포 식당", "헌책방 골목", "천문대 별 보기", "식물원 온실", "국악 공연",
    "만화 캐릭터 박물관", "떡 박물관", "전망 좋은 공원", "국악 체험",
]
OOD_DEV = [("제주도 오름 추천", "reject"), ("서울 스키 리조트", "reject")]
OOD_TEST = [(q, "reject") for q in [
    "대구 막창 골목", "경주 불국사 입장료", "강릉 커피거리", "서울 카지노", "서울 워터파크", "볼링장 추천",
    "PC방 많은 곳", "에버랜드 가는 법", "서핑할 수 있는 곳", "인천 차이나타운", "수원 화성 야경", "클라이밍장",
    "방탈출 카페", "키즈카페 추천"]]
WEIRD_DEV = [("ㅋㅋㅋㅋ", "reject", None)]
WEIRD_TEST = [
    ("????", "reject", None),
    ("asdfgh", "reject", None),
    ("박물관박물관박물관박물관", "answer", {"categories": ["박물관"]}),
    ("gangnam gallery", "answer", {"district": "강남구", "categories": ["전시"]}),
    ("용산구 박물간", "answer", {"district": "용산구", "categories": ["박물관"]}),
    ("Mapo park", "answer", {"district": "마포구", "categories": ["공원"]}),
    ("강남구에서 무료로 갈 수 있는 미술관 알려주세요 제발요!!!", "answer", {"district": "강남구", "categories": ["전시"], "free": True}),
]


# holdout: 수정(기호 입력·카테고리 밖 정답·한 글자 낱말·없는 주제) 뒤에 새로 만든 같은 유형의 질문.
# 수정은 test 에서 발견한 문제를 보고 했으므로, 수정 효과는 이 holdout 으로 따로 잰다. 판정은 모두 needs_review.
HOLDOUT = [
    ("weird", "!!!", "reject", None),
    ("weird", "12345", "reject", None),
    ("weird", "ㅎㅎㅎ", "reject", None),
    ("ood", "당구장 추천", "reject", None),
    ("ood", "보드게임 카페", "reject", None),
    ("ood", "수상스키 타는 곳", "reject", None),
    ("ood", "코인노래방", "reject", None),
    ("general", "중고차 시장", "answer", None),
    ("general", "청과물 시장", "answer", None),
    ("general", "기계 공구 시장", "answer", None),
    ("general", "악기 상가 구경", "answer", None),
    ("general", "김치 박물관", "answer", None),
    ("general", "책 박물관", "answer", None),
    ("general", "꽃 구경하기 좋은 거리", "answer", None),
]


def load():
    with open(ROOT / "data/processed/places.csv", encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r.get("lat") and r.get("lng")]


def is_free(fee):
    f = fee.replace(" ", "")
    return f in {"0", "무료", "없음"} or f.startswith("무료")


ORD = re.compile(r"(첫|둘|셋|넷|다섯)째|마지막|격주")


def closed_weekly(c, day):
    hits = [m.start() for m in re.finditer(rf"{day}요일", c or "")]
    hits += [m.start() for m in re.finditer(rf"(?:^|[,\s·/]){day}(?=,|$|\s|/)", c or "")]
    return any(not ORD.search(c[max(0, h - 8):h]) for h in hits)


def match(r, g):
    """규칙 정답 판정 (앱 코드와 독립적으로 원본 CSV 값으로만)."""
    if g.get("district") and r["district"] != g["district"]:
        return False
    if g.get("categories") and r["category"] not in g["categories"]:
        return False
    if g.get("free") and not is_free(r["fee"]):
        return False
    if g.get("station") and r["nearest_subway"] != g["station"]:
        return False
    if g.get("max_m") and not (r["nearest_subway_m"] and float(r["nearest_subway_m"]) <= g["max_m"]):
        return False
    for d in g.get("open_on", ""):
        if closed_weekly(r["closed_days"], d):
            return False
    return True


def gen_conditions(rows, n, rng, used):
    """템플릿 질문 자동 생성. 정답이 2곳 이상이고 4곳 이하만 있는 조합은 피하지 않되, 0곳은 만들지 않는다."""
    gus = Counter(r["district"] for r in rows)
    stations = Counter(r["nearest_subway"] for r in rows if r["nearest_subway"])
    top_st = [s for s, c in stations.most_common(80) if c >= 6]
    templates = [
        ("{gu} {cw}", lambda gu, cw, st, d: {"district": gu, "categories": [CATWORD[cw]]}),
        ("{gu}에 있는 무료 {cw}", lambda gu, cw, st, d: {"district": gu, "categories": [CATWORD[cw]], "free": True}),
        ("{st} 근처 {cw}", lambda gu, cw, st, d: {"station": st, "categories": [CATWORD[cw]]}),
        ("{d}요일에 여는 {cw}", lambda gu, cw, st, d: {"categories": [CATWORD[cw]], "open_on": d}),
        ("{gu} {cw} 역에서 가까운 곳", lambda gu, cw, st, d: {"district": gu, "categories": [CATWORD[cw]], "max_m": 500}),
        ("비 오는 날 {gu}에서 갈 만한 곳", lambda gu, cw, st, d: {"district": gu, "categories": INDOOR}),
        ("주말에 여는 {cw}", lambda gu, cw, st, d: {"categories": [CATWORD[cw]], "open_on": "토일"}),
        ("{gu} 무료 {cw} 추천해줘", lambda gu, cw, st, d: {"district": gu, "categories": [CATWORD[cw]], "free": True}),
    ]
    out = []
    tries = 0
    while len(out) < n and tries < 5000:
        tries += 1
        tpl, rule = templates[len(out) % len(templates)] if tries < 200 else rng.choice(templates)
        gu = rng.choice(list(gus))
        cw = rng.choice(list(CATWORD))
        st = rng.choice(top_st)
        d = rng.choice("월화수목금토일")
        # 역 이름은 사람이 부르는 대로 ('서울역역' -> '서울역')
        q = tpl.format(gu=gu, cw=cw, st=st.replace("역역", "역"), d=d)
        g = rule(gu, cw, st, d)
        if q in used:
            continue
        gold = [r["id"] for r in rows if match(r, g)]
        if len(gold) < 2:
            continue
        used.add(q)
        out.append((q, g, len(gold)))
    return out


def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ev", ROOT / "tests/eval_chat.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rows = load()
    rng = random.Random(20261203)
    used = set()
    qs = []

    def add(split, group, q, expect, rule=None, note=""):
        qs.append({"id": f"{split}-{len([x for x in qs if x['split'] == split]) + 1:03d}", "split": split, "group": group,
                   "question": q, "expect": expect, "gold_rule": rule, "note": note})
        used.add(q)

    for g, q, e, rule in OLD:
        add("dev", g, ev.LONG if q is None else q, e, rule, "기존 30문항")
    for q in GENERAL_DEV:
        add("dev", "general", q, "answer")
    for q, g, n in gen_conditions(rows, 3, rng, used):
        add("dev", "condition", q, "answer", g, f"자동 생성, 정답 {n}곳")
    for q, e in OOD_DEV:
        add("dev", "ood", q, e)
    for q, e, rule in WEIRD_DEV:
        add("dev", "weird", q, e, rule)

    for q in GENERAL_TEST:
        add("test", "general", q, "answer")
    for q, g, n in gen_conditions(rows, 21, rng, used):
        add("test", "condition", q, "answer", g, f"자동 생성, 정답 {n}곳")
    for q, e in OOD_TEST:
        add("test", "ood", q, e)
    for q, e, rule in WEIRD_TEST:
        add("test", "weird", q, e, rule)

    for g, q, e, rule in HOLDOUT:
        add("holdout", g, q, e, rule, "수정 뒤 추가한 holdout")

    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        for x in qs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    c = Counter((x["split"], x["group"]) for x in qs)
    print(len(qs), dict(sorted(c.items())))


if __name__ == "__main__":
    main()
