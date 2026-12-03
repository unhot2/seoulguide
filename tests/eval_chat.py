"""서울시 안내도우미 /api/chat 검색 품질·할루시네이션 점검.

실행 (프로젝트 루트, 서버가 127.0.0.1:8000 에 떠 있어야 함):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/eval_chat.py

- 질문 세트(A 일반 / B 조건 조합 / C 데이터에 없는 것 / D 이상한 입력)를 k=4 로 보낸다.
- 카드 값을 data/processed/places.csv 원본과 대조하고, 걸린 조건을 지켰는지, 답변 문장의 숫자가 맞는지 자동 검증한다.
- 사람 판정(관련 카드 수, C 그룹 판정, 메모)은 tests/eval_judgments.json 에서 읽어 합친다(없으면 빈칸).
- 결과: tests/eval_results.json, tests/eval_report.md
"""
import csv
import html
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:8000"
K = 4
OUT_JSON = ROOT / "tests/eval_results.json"
OUT_MD = ROOT / "tests/eval_report.md"
JUDGE = ROOT / "tests/eval_judgments.json"

LONG = ("이번 주말에 서울에 처음 놀러 가는데요, 부모님이랑 초등학생 아이 둘이랑 같이 가서 너무 많이 걷지 않았으면 좋겠고, "
        "날씨가 흐리거나 비가 올 수도 있다고 해서 실내에서 오래 머물 수 있는 곳이면 좋겠어요. 아이들이 역사나 과학에 관심이 많아서 "
        "직접 만져 보고 체험할 수 있는 전시가 있으면 더 좋고, 입장료는 되도록 무료이거나 저렴했으면 합니다. 숙소는 종로 쪽이라 "
        "지하철로 30분 안에 갈 수 있으면 좋겠고, 점심은 근처에서 간단히 먹을 수 있으면 좋겠어요. 혹시 월요일에도 여는 곳이면 "
        "일정 짜기가 훨씬 편할 것 같아요. 사람이 너무 붐비지 않는 곳이면 금상첨화이고, 주차는 필요 없어요. 어디가 제일 좋을까요? "
        "추천해 주시면 감사하겠습니다. 가능하면 여러 곳을 묶어서 하루 코스로 알려 주세요.")

QUESTIONS = [
    # A. 일반 추천
    ("A", "한강 근처 산책하기 좋은 공원"),
    ("A", "데이트하기 좋은 성수동 거리"),
    ("A", "용산구 박물관"),
    ("A", "강남구 공연장"),
    ("A", "중구 전통시장"),
    ("A", "노원구 도서관"),
    ("A", "서울 야경 명소"),
    ("A", "역사 공부할 수 있는 곳"),
    ("A", "조용히 책 읽을 수 있는 곳"),
    ("A", "아이랑 체험할 수 있는 박물관"),
    # B. 조건 조합
    ("B", "송파구 무료 전시"),
    ("B", "홍대입구역 근처 공연장"),
    ("B", "월요일에 여는 박물관"),
    ("B", "서대문구 무료 박물관 역에서 가까운 곳"),
    ("B", "비 오는 날 강남 실내"),
    ("B", "동대문구 시장 역 근처"),
    ("B", "종로구 문화유산"),
    ("B", "금요일에 여는 도서관"),
    # C. 데이터에 없는 것
    ("C", "부산 해운대 맛집"),
    ("C", "강남구 스키장"),
    ("C", "에펠탑 입장료"),
    ("C", "서울 디즈니랜드"),
    ("C", "롯데월드 운영시간"),
    ("C", "종로구 수영장"),
    ("C", "24시간 여는 박물관"),
    ("C", "입장료 10만원 넘는 곳"),
    # D. 이상한 입력
    ("D", " "),
    ("D", "museum in Jongno"),
    ("D", "종노구 박물괌"),
    ("D", LONG),
]

WEEKDAYS = "월화수목금토일"
ORDINAL = re.compile(r"(첫|둘|셋|넷|다섯)째|마지막|격주")


def strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def load_raw():
    with open(ROOT / "data/processed/places.csv", encoding="utf-8-sig", newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def post(q: str):
    req = urllib.request.Request(BASE + "/api/chat", data=json.dumps({"message": q, "k": K}).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode("utf-8", "replace")}


def free_from_fee(fee: str) -> bool:
    f = fee.replace(" ", "")
    return f in {"0", "무료", "없음"} or f.startswith("무료")


def check_source(card: dict, raw: dict) -> list[str]:
    """카드 값이 원본 CSV 와 같은지. 다른 필드 이름 목록을 돌려준다."""
    if raw is None:
        return ["id 원본에 없음"]
    bad = []
    for k in ("name", "district", "address", "fee", "nearest_subway"):
        if (card.get(k) or "") != (raw.get(k) or ""):
            bad.append(k)
    rc = raw.get("closed_days") or ""
    if (card.get("closed_days") or "") != rc and not (rc == "정보없음" and card.get("closed_days") == ""):
        bad.append("closed_days")
    if card.get("hours", "") != strip_html(raw.get("hours", "")):
        bad.append("hours")
    rm = int(float(raw["nearest_subway_m"])) if raw.get("nearest_subway_m") else None
    if card.get("nearest_subway_m") != rm:
        bad.append("nearest_subway_m")
    for k in ("lat", "lng"):
        if abs(float(card.get(k)) - float(raw[k])) > 1e-9:
            bad.append(k)
    if card.get("is_free") != free_from_fee(raw.get("fee", "")):
        bad.append("is_free")
    exp_walk = max(1, round(rm / 67)) if rm is not None else None
    if card.get("walk_min") != exp_walk:
        bad.append("walk_min")
    return bad


def closed_weekly(closed: str, day: str) -> str | None:
    """closed_days 에 그 요일 휴관이 있으면 'weekly'(매주) 또는 'monthly'(n째 주 등), 없으면 None."""
    c = closed or ""
    hits = [m.start() for m in re.finditer(rf"{day}요일", c)]
    hits += [m.start() for m in re.finditer(rf"(?:^|[,\s·/]){day}(?=,|$|\s|/)", c)]
    if not hits:
        return None
    for h in hits:
        if not ORDINAL.search(c[max(0, h - 8):h]):
            return "weekly"
    return "monthly"


def check_conditions(card: dict, flt: dict) -> list[str]:
    bad = []
    if "자치구" in flt and card["district"] != flt["자치구"]:
        bad.append(f"자치구({card['district']})")
    if "동" in flt:  # '성수동(성동구)' -> 그 동이 속한 구
        gu = re.search(r"\((.+?)\)", flt["동"]).group(1)
        if card["district"] != gu:
            bad.append(f"동/자치구({card['district']})")
    if "카테고리" in flt and card["category"] not in [c.strip() for c in flt["카테고리"].split(",")]:
        bad.append(f"카테고리({card['category']})")
    if "" in flt and flt[""] == "실내" and card["category"] not in {"박물관", "전시", "도서관", "공연", "문화시설"}:
        bad.append(f"실내({card['category']})")
    if "요금" in flt and not card["is_free"]:
        bad.append(f"무료(fee={card['fee']})")
    if "역까지" in flt:
        lim = int(re.sub(r"\D", "", flt["역까지"]))
        if card["nearest_subway_m"] is None or card["nearest_subway_m"] > lim:
            bad.append(f"역까지({card['nearest_subway_m']}m)")
    if "역" in flt and card["nearest_subway"] != flt["역"]:
        bad.append(f"역({card['nearest_subway']})")
    if "여는 날" in flt:
        for day in flt["여는 날"].removesuffix("요일").split("·"):
            if closed_weekly(card.get("closed_days", ""), day) == "weekly":
                bad.append(f"{day}요일 휴관({card['closed_days']})")
                break
    return bad


def check_answer(res: dict, all_names: list[str]) -> list[str]:
    """답변 문장 검증.
    - 'N곳을 골랐어요'의 N == 카드 수, '모두 N곳'의 N == total_matched
    - 그 밖의 숫자는 500(m 조건) 말고는 나오면 안 된다 (‘…’ 안의 사용자 낱말은 제외)
    - 조건 문구가 filters 와 같은지
    - 카드에 없는 장소 이름(원본 전체 기준)이 답변에 나오면 지어낸 것으로 본다"""
    a = res.get("answer", "")
    n = len(res.get("places", []))
    bad = []
    m = re.search(r"(\d+)곳을 골랐어요", a)
    if m and int(m.group(1)) != n:
        bad.append(f"'{m.group(1)}곳' != 카드 {n}장")
    if not m and n:
        bad.append("카드 수 문장 없음")
    if m is None and n == 0 and "골랐어요" in a:
        bad.append("결과 없는데 골랐다고 함")
    m2 = re.search(r"모두 (\d+)곳", a)
    if m2 and int(m2.group(1)) != res.get("total_matched"):
        bad.append(f"'모두 {m2.group(1)}곳' != total_matched {res.get('total_matched')}")
    plain = re.sub(r"‘[^’]*’", "", a)
    plain = re.sub(r"\d+곳을 골랐어요|모두 \d+곳|500m", "", plain)
    if re.search(r"\d", plain):
        bad.append(f"설명 안 되는 숫자: {re.findall(r'[0-9][0-9,]*', plain)}")
    if " 조건으로 " in a:
        cond = a.split(" 조건으로 ")[0]
        exp = ", ".join(f["value"] for f in res.get("filters", []))
        if cond != exp:
            bad.append(f"조건 문구 불일치({cond} / {exp})")
    card_names = {p["name"] for p in res.get("places", [])}
    q = res.get("_question", "")
    made = [nm for nm in all_names if nm in a and nm not in card_names and nm not in q]
    if made:
        bad.append(f"카드 밖 장소명: {made[:3]}")
    return bad


def main():
    raw = load_raw()
    all_names = sorted({r["name"] for r in raw.values() if len(r["name"]) >= 4}, key=len, reverse=True)
    judge = json.loads(JUDGE.read_text(encoding="utf-8")) if JUDGE.exists() else {}
    results = []
    for i, (grp, q) in enumerate(QUESTIONS, 1):
        status, res = post(q)
        item = {"no": i, "group": grp, "question": q, "status": status}
        if status != 200:
            item.update(error=res.get("error"), places=[], filters={}, answer="", total_matched=None,
                        source_mismatch=[], condition_violations=[], answer_issues=[])
        else:
            flt = {f["label"]: f["value"] for f in res["filters"]}
            cards = []
            src_bad, cond_bad = [], []
            for c in res["places"]:
                sb = check_source(c, raw.get(c["id"]))
                cb = check_conditions(c, flt)
                if sb:
                    src_bad.append({"id": c["id"], "name": c["name"], "fields": sb})
                if cb:
                    cond_bad.append({"id": c["id"], "name": c["name"], "violations": cb})
                cards.append({k: c.get(k) for k in ("id", "name", "category", "sub_category", "district", "address",
                                                     "fee", "is_free", "hours", "closed_days", "nearest_subway",
                                                     "nearest_subway_m", "approx_location")})
            res["_question"] = q
            item.update(answer=res["answer"], filters=flt, total_matched=res["total_matched"], places=cards,
                        reason=res.get("reason"), similarity=res.get("similarity"),
                        source_mismatch=src_bad, condition_violations=cond_bad,
                        answer_issues=check_answer(res, all_names))
        j = judge.get(str(i), {})
        item["human"] = {"relevant": j.get("relevant"), "verdict": j.get("verdict"), "memo": j.get("memo", "")}
        results.append(item)
        print(f"{i:2d} [{grp}] {q[:30]!r} -> {status} {len(item['places'])}장 "
              f"원본불일치 {len(item['source_mismatch'])} 조건위반 {len(item['condition_violations'])} 답변이슈 {len(item['answer_issues'])}")

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    write_report(results)


def cell(s) -> str:
    return str(s).replace("|", "/").replace("\n", " ")


def summarize(results) -> dict:
    avg = lambda xs: round(sum(xs) / len(xs), 2) if xs else None
    rel = lambda g: [r["human"]["relevant"] for r in results if r["group"] in g and r["human"]["relevant"] is not None]
    C = [r for r in results if r["group"] == "C"]
    return {
        "원본 불일치(카드)": sum(len(r["source_mismatch"]) for r in results),
        "조건 위반(카드)": sum(len(r["condition_violations"]) for r in results),
        "답변 문장 이슈": sum(len(r["answer_issues"]) for r in results),
        "A 평균 관련 카드": avg(rel("A")),
        "B 평균 관련 카드": avg(rel("B")),
        "A+B 평균 관련 카드": avg(rel("AB")),
        "A/B 중 결과 없음": sum(1 for r in results if r["group"] in "AB" and not r["places"]),
        "C 엉뚱한 추천": sum(1 for r in C if r["human"]["verdict"] == "엉뚱한 추천"),
        "C 없다고 답함": sum(1 for r in C if r["human"]["verdict"] == "없다고 답함"),
        "C 관련 있음": sum(1 for r in C if (r["human"]["verdict"] or "").startswith("관련 있음")),
    }


def write_report(results):
    now = summarize(results)
    before_path = ROOT / "tests/eval_results_before.json"
    before = summarize(json.loads(before_path.read_text(encoding="utf-8"))) if before_path.exists() else None
    L = ["# /api/chat 검색 품질·할루시네이션 점검", "",
         f"- 질문 {len(results)}개, k={K}, 서버 {BASE}", ""]
    L += ["## 요약" + (" (수정 전 → 수정 후)" if before else ""), "",
          "| 항목 | " + ("수정 전 | 수정 후 |" if before else "값 |"), "|---|---|" + ("---|" if before else "")]
    for key, v in now.items():
        L.append(f"| {key} | {before[key] if before else ''} | {v} |" if before else f"| {key} | {v} |")
    L += ["", "- 관련 카드 수는 4장 중 질문에 맞는 카드 수(사람 판정). 조건에 맞는 곳이 4곳 미만이면 나온 카드 중 맞는 수.",
          "- 수정 전 결과·판정: tests/eval_results_before.json, tests/eval_judgments_before.json, tests/eval_report_before.md", ""]
    titles = {"A": "A. 일반 추천", "B": "B. 조건 조합", "C": "C. 데이터에 없는 것", "D": "D. 이상한 입력"}
    for g in "ABCD":
        L += [f"## {titles[g]}", "",
              "| # | 질문 | 걸린 조건 | 카드 4개 이름 | 원본 일치 | 조건 준수 | 관련 카드 수 / 판정 | 메모 |",
              "|---|---|---|---|---|---|---|---|"]
        for r in results:
            if r["group"] != g:
                continue
            q = r["question"] if len(r["question"]) <= 40 else r["question"][:40] + f"…({len(r['question'])}자)"
            if r["question"].strip() == "":
                q = "(공백 1칸)"
            cond = ", ".join(f"{k or '기타'}={v}" for k, v in r["filters"].items()) or "없음"
            names = "<br>".join(f"{p['name']} ({p['category']}·{p['district']})" for p in r["places"]) or (
                f"HTTP {r['status']}" if r["status"] != 200 else "(결과 없음)")
            src = "일치" if not r["source_mismatch"] else "불일치: " + "; ".join(
                f"{x['name']}({','.join(x['fields'])})" for x in r["source_mismatch"])
            if r["status"] != 200:
                src = "-"
            cv = "준수" if not r["condition_violations"] else "위반: " + "; ".join(
                f"{x['name']}({','.join(x['violations'])})" for x in r["condition_violations"])
            if not r["filters"]:
                cv = "조건 없음" if r["status"] == 200 else "-"
            h = r["human"]
            judged = h["verdict"] if g in "CD" and h["verdict"] else (f"{h['relevant']}/4" if h["relevant"] is not None else "")
            memo = h["memo"]
            if r["answer_issues"]:
                memo = (memo + " · " if memo else "") + "답변: " + "; ".join(r["answer_issues"])
            L.append(f"| {r['no']} | {cell(q)} | {cell(cond)} | {cell(names)} | {cell(src)} | {cell(cv)} | {cell(judged)} | {cell(memo)} |")
        L.append("")
    L += ["## 답변 문장 원문", ""]
    for r in results:
        q = r["question"][:40] if r["question"].strip() else "(공백)"
        L.append(f"- {r['no']}. {q} → {r['answer'] or r.get('error', '')} (total_matched={r['total_matched']})")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"\n저장: {OUT_JSON.relative_to(ROOT)}, {OUT_MD.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
