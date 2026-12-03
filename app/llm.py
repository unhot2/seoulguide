"""검색 결과(카드)를 근거로 LLM 이 짧은 설명을 쓴다. 근거 검사를 통과한 문장만 내보낸다.

환경변수
- LLM_PROVIDER: ollama(기본) | anthropic | none
- LLM_MODEL:    ollama 기본 exaone3.5:7.8b, anthropic 기본 claude-haiku-5-5
- OLLAMA_URL:   기본 http://127.0.0.1:11434
- LLM_TIMEOUT:  초, 기본 60
anthropic 은 ANTHROPIC_API_KEY 가 있을 때만 쓴다. 실패·타임아웃·꺼짐이면 llm_used=False 로 돌려주고
화면은 기존 규칙 문장만 보여 준다.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field

from .places import Place, strip_html

PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
DEFAULT_MODEL = {"ollama": "exaone3.5:7.8b", "anthropic": "claude-haiku-5-5"}
MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODEL.get(PROVIDER, "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "45"))

SYSTEM = """당신은 '서울시 안내도우미'입니다. 사용자의 질문과, 서울시 공공데이터에서 검색한 장소 카드만 보고 한국어로 짧게 안내합니다.

규칙:
1. 카드에 적힌 내용만 근거로 씁니다. 카드에 없는 장소, 요금, 운영시간, 날짜, 거리, 사실은 절대 쓰지 않습니다.
2. 장소 이름은 카드에 적힌 그대로 씁니다. 장소는 [1], [2] 처럼 카드 번호로 가리키고, 없는 번호는 쓰지 않습니다.
3. 요금·운영시간이 '정보 없음'이면 "데이터에 없어요"라고 씁니다. 짐작하지 않습니다.
4. 질문에 덜 맞는 카드는 덜 맞다고 솔직하게 말합니다.

형식(꼭 지키기):
첫 부분: 질문에 맞춘 전체 안내 2~3문장.
그다음: 카드마다 한 줄씩 "[번호] 이름 — 추천 이유 한 문장".
인사말, 마크다운 제목·굵은 글씨, 이모지는 쓰지 않습니다."""


@dataclass
class LLMResult:
    text: str = ""
    llm_used: bool = False
    provider: str = PROVIDER
    model: str = MODEL
    ms: int = 0
    error: str = ""
    grounded_check: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------- 프롬프트 ----------------
def card_block(i: int, p: Place) -> str:
    walk = f"{p.nearest_subway} {p.nearest_subway_m}m" if p.nearest_subway else "정보 없음"
    desc = strip_html(p.description)[:150] or "정보 없음"
    closed = "" if p.closed_days in ("정보없음", "") else p.closed_days
    return (f"[{i}] {p.name}\n"
            f"- 종류: {p.category}{'/' + p.sub_category if p.sub_category else ''}, 구: {p.district}\n"
            f"- 주소: {p.address}\n"
            f"- 가까운 역: {walk}\n"
            f"- 요금: {p.fee or '정보 없음'}\n"
            f"- 운영시간: {strip_html(p.hours) or '정보 없음'}\n"
            f"- 휴관일: {closed or '정보 없음'}\n"
            f"- 설명: {desc}")


ROUTE_SYSTEM = """당신은 '서울시 안내도우미'입니다. 아래 '계산된 지하철 경로'와 '도착지 카드'만 보고 한국어로 2~3문장 길찾기 안내를 씁니다.

규칙:
1. 계산된 경로에 적힌 호선, 역 이름, 역 수, 분만 씁니다. 다른 노선·역·출구 번호·버스·시간은 절대 쓰지 않습니다.
2. 시간은 '약 ○분'으로, 추정값이라고 밝힙니다.
3. 도착지 카드에 운영시간·요금이 있으면 한 문장으로 덧붙일 수 있습니다. 없으면 쓰지 않습니다.
4. 인사말, 마크다운, 이모지는 쓰지 않습니다."""


def route_prompt(question: str, route: dict, places: list[Place]) -> str:
    legs = "\n".join(f"- {l['line_name']}: {l['board']} 승차 → {l['alight']} 하차 ({l['stops']}개 역)" for l in route.get("legs", []))
    card = card_block(1, places[0]) if places else "(도착지가 역이라 카드 없음)"
    return (f"질문: {question}\n\n계산된 지하철 경로 (서울교통공사 1~8호선 데이터, 추정):\n"
            f"출발: {route['origin']} ({route['origin_station']})\n도착: {route['dest']} (내릴 역 {route['dest_station']})\n{legs}\n"
            f"- 환승 {route['transfers']}번, 열차 약 {route['ride_min']}분, 내린 뒤 도보 약 {route['walk_m']}m(약 {route['walk_min']}분), 모두 약 {route['total_min']}분\n\n"
            f"도착지 카드:\n{card}\n\n위 경로만 근거로 규칙대로 안내해 주세요.")


def route_check(text: str, route: dict, places: list[Place]) -> tuple[str, dict]:
    """길찾기 설명 근거 검사: 호선 번호·역 이름·숫자가 계산값과 다르면 그 문장을 뺀다."""
    lines = {l["line"] for l in route.get("legs", [])}
    stations = {route["origin_station"], route["dest_station"]} | {l["board"] for l in route["legs"]} | {l["alight"] for l in route["legs"]}
    stations = {s.removesuffix("역") for s in stations}
    if places and places[0].nearest_subway:
        stations.add(re.sub(r"\(.*?\)", "", places[0].nearest_subway).removesuffix("역"))
    nums = {str(route[k]) for k in ("ride_min", "transfers", "walk_m", "walk_min", "total_min")} | lines | \
           {str(l["stops"]) for l in route["legs"]}
    if places:
        p = places[0]
        for v in (p.name, p.address, p.fee, strip_html(p.hours), p.closed_days, strip_html(p.description)[:150]):
            nums |= _numbers(v)
    parts = [x for x in re.split(r"(?<=[.!?。])\s+|\n+", text.strip()) if x.strip()]
    kept, removed = [], []
    for sent in parts:
        why = []
        bad_lines = [n for n in re.findall(r"(\d+)\s*호선", sent) if n not in lines]
        if bad_lines:
            why.append(f"경로에 없는 호선 {bad_lines}")
        bad_st = [m for m in re.findall(r"([가-힣0-9]{2,10})역", sent) if m not in stations and m not in route["dest"]]
        if bad_st:
            why.append(f"경로에 없는 역 {bad_st[:3]}")
        body = re.sub(r"\d+\s*호선", "", sent)
        bad_nums = [n for n in _numbers(body) if n not in nums]
        if bad_nums:
            why.append(f"계산값과 다른 숫자 {bad_nums[:3]}")
        (removed if why else kept).append({"sentence": sent, "why": why} if why else sent)
    return "\n".join(kept), {"ok": not removed, "sentences": len(parts), "removed": removed}


def build_prompt(question: str, places: list[Place], conditions: list[str], notes: list[str]) -> str:
    cards = "\n\n".join(card_block(i + 1, p) for i, p in enumerate(places))
    extra = ""
    if conditions:
        extra += f"적용한 조건: {', '.join(conditions)}\n"
    if notes:
        extra += f"검색 안내: {' '.join(notes)}\n"
    return f"질문: {question}\n{extra}\n장소 카드 {len(places)}개:\n\n{cards}\n\n위 카드만 근거로 규칙대로 안내해 주세요."


# ---------------- 호출 ----------------
def _ollama(system: str, prompt: str) -> str:
    body = {"model": MODEL, "stream": False, "keep_alive": "30m", "options": {"temperature": 0.2, "num_predict": 400},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read().decode("utf-8"))["message"]["content"]


def _anthropic(system: str, prompt: str) -> str:
    import anthropic  # 선택 의존성: pip install anthropic
    client = anthropic.Anthropic(timeout=TIMEOUT, max_retries=1)
    resp = client.messages.create(
        model=MODEL, max_tokens=2000, system=system,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("refusal")
    return "".join(b.text for b in resp.content if b.type == "text")


def available() -> bool:
    if PROVIDER == "none":
        return False
    if PROVIDER == "anthropic":
        return bool(os.getenv("ANTHROPIC_API_KEY"))
    return True


def complete(system: str, prompt: str) -> str:
    if PROVIDER == "anthropic":
        return _anthropic(system, prompt)
    return _ollama(system, prompt)


# ---------------- 근거 검사 ----------------
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(s: str) -> set[str]:
    return {n.replace(",", "") for n in NUM.findall(s or "")}


def grounded_filter(text: str, places: list[Place], all_names: list[str], question: str = "") -> tuple[str, dict]:
    """LLM 출력을 문장 단위로 검사해 근거 없는 문장을 뺀다.
    (a) 카드에 없는 장소 이름(원본 전체 이름 목록 기준) (b) 카드 값에 없는 숫자(요금·시간·거리 등) (c) 없는 번호 [n]"""
    card_names = {p.name for p in places}
    # 카드에 보여 준 글(이름·주소·설명 앞부분)에 나오는 고유명사는 카드 밖 장소로 보지 않는다 ('북한산'이 공원 설명에 있는 경우)
    card_text = " ".join(f"{p.name} {p.address} {strip_html(p.description)[:150]}" for p in places)
    allowed_nums = _numbers(question)  # 질문에 나온 숫자('24시간')는 다시 말해도 된다
    for i, p in enumerate(places):
        allowed_nums |= {str(i + 1)}
        for v in (p.name, p.address, p.fee, strip_html(p.hours), p.closed_days, p.nearest_subway,
                  str(p.nearest_subway_m or ""), strip_html(p.description)[:150]):
            allowed_nums |= _numbers(v)
        if p.nearest_subway_m:
            allowed_nums.add(str(max(1, round(p.nearest_subway_m / 67))))  # 도보 분
    # 줄바꿈과 문장 끝으로 나눈다
    parts = [x for x in re.split(r"(?<=[.!?。])\s+|\n+", text.strip()) if x.strip()]
    kept, removed = [], []
    for sent in parts:
        why = []
        for n in re.findall(r"\[(\d+)\]", sent):
            if not 1 <= int(n) <= len(places):
                why.append(f"없는 번호 [{n}]")
        other = [nm for nm in all_names if nm in sent and nm not in card_names
                 and not any(nm in c for c in card_names) and nm not in card_text]
        if other:
            why.append(f"카드 밖 장소 {other[:2]}")
        body = re.sub(r"\[\d+\]", "", sent)
        bad_nums = [n for n in _numbers(body) if n not in allowed_nums]
        if bad_nums:
            why.append(f"근거 없는 숫자 {bad_nums[:3]}")
        (removed if why else kept).append({"sentence": sent, "why": why} if why else sent)
    check = {"ok": not removed, "sentences": len(parts), "removed": removed}
    return "\n".join(kept), check


def explain(question: str, places: list[Place], conditions: list[str], notes: list[str],
            all_names: list[str], route: dict | None = None) -> LLMResult:
    res = LLMResult()
    if route:
        return _explain_route(question, route, places, res)
    if not places:
        res.error = "카드 없음 (LLM 을 부르지 않음)"
        return res
    if not available():
        res.error = f"LLM 꺼짐 (LLM_PROVIDER={PROVIDER})"
        return res
    t = time.perf_counter()
    try:
        raw = complete(SYSTEM, build_prompt(question, places, conditions, notes))
    except (urllib.error.URLError, TimeoutError, OSError, RuntimeError, KeyError, ValueError) as e:
        res.ms = int((time.perf_counter() - t) * 1000)
        res.error = f"{type(e).__name__}: {e}"[:200]
        return res
    except Exception as e:  # anthropic SDK 오류 등
        res.ms = int((time.perf_counter() - t) * 1000)
        res.error = f"{type(e).__name__}: {e}"[:200]
        return res
    res.ms = int((time.perf_counter() - t) * 1000)
    raw = re.sub(r"\*\*|__|^#+\s*", "", raw, flags=re.M)  # 굵은 글씨·제목 기호 제거
    text, check = grounded_filter(raw, places, all_names, question)
    check["raw"] = raw
    res.grounded_check = check
    # 절반 넘게 빠졌거나 남은 게 없으면 쓰지 않는다(규칙 문장으로 폴백)
    if not text.strip() or len(check["removed"]) * 2 > check["sentences"]:
        res.error = "근거 검사 실패로 폴백"
        return res
    res.text, res.llm_used = text, True
    return res


def _explain_route(question: str, route: dict, places: list[Place], res: LLMResult) -> LLMResult:
    if not available():
        res.error = f"LLM 꺼짐 (LLM_PROVIDER={PROVIDER})"
        return res
    t = time.perf_counter()
    try:
        raw = complete(ROUTE_SYSTEM, route_prompt(question, route, places))
    except Exception as e:  # 연결 실패·타임아웃 등은 폴백
        res.ms = int((time.perf_counter() - t) * 1000)
        res.error = f"{type(e).__name__}: {e}"[:200]
        return res
    res.ms = int((time.perf_counter() - t) * 1000)
    raw = re.sub(r"\*\*|__|^#+\s*", "", raw, flags=re.M)
    text, check = route_check(raw, route, places)
    check["raw"] = raw
    res.grounded_check = check
    if not text.strip() or len(check["removed"]) * 2 > check["sentences"]:
        res.error = "근거 검사 실패로 폴백"
        return res
    res.text, res.llm_used = text, True
    return res
