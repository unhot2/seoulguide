"""서울시 안내도우미 API 서버.

실행 (프로젝트 루트에서):
    uvicorn app.main:app --reload
브라우저: http://127.0.0.1:8000
"""
import re
import threading
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from urllib.parse import quote

from . import llm, route
from .places import load_places, load_stations
from .retriever import Filters, KeywordRetriever, RetrievalResult

ROOT = Path(__file__).resolve().parent.parent

PLACES = load_places()
BY_ID = {p.id: p for p in PLACES}
ALL_STATIONS = {re.sub(r"\(.*?\)", "", p.nearest_subway).strip().removesuffix("역") for p in PLACES if p.nearest_subway}
ALL_NAMES = sorted({p.name for p in PLACES if len(p.name) >= 3}, key=len, reverse=True)  # 근거 검사용
STATIONS = load_stations()


def make_retriever():
    """data/vectordb 가 있으면 vector 검색, 없으면 키워드 검색으로 동작."""
    try:
        from .vector_retriever import DB_DIR, VectorRetriever
        if DB_DIR.exists():
            return VectorRetriever(PLACES)
        print("[안내] data/vectordb 가 없어 키워드 검색으로 실행합니다. python -m ingest.build_vectordb 를 먼저 돌려 주세요.")
    except Exception as e:  # chromadb 미설치, 컬렉션 없음 등
        print(f"[안내] vector DB 를 열지 못해 키워드 검색으로 실행합니다: {e}")
    return KeywordRetriever(PLACES)


RETRIEVER = make_retriever()


def _warm_up():
    """첫 질문이 느리지 않게 임베딩 모델·형태소 분석기·LLM 을 미리 올려 둔다 (서버 시작을 막지 않도록 백그라운드)."""
    try:
        RETRIEVER.retrieve("워밍업 박물관")
        if llm.available() and llm.PROVIDER == "ollama":
            llm.complete("한 단어로 답하세요.", "안녕")
    except Exception as e:  # 워밍업 실패는 서비스에 영향 없음
        print(f"[안내] 워밍업 실패: {e}")


threading.Thread(target=_warm_up, daemon=True).start()

app = FastAPI(title="서울시 안내도우미")


@app.middleware("http")
async def utf8_json(request, call_next):
    # PowerShell 등에서 한글이 깨지지 않도록 JSON 응답에 charset 명시
    resp = await call_next(request)
    if resp.headers.get("content-type") == "application/json":
        resp.headers["content-type"] = "application/json; charset=utf-8"
    if not request.url.path.startswith("/api/"):
        # 화면 파일(index.html, app.js, style.css)은 매번 새로 확인하게 해서, 코드를 고친 뒤 옛 app.js 가 캐시로 남지 않게 한다
        resp.headers["cache-control"] = "no-cache"
    return resp


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    k: int = Field(default=4, ge=1, le=12)


def card(p):
    c = p.to_card()
    c["station_latlng"] = STATIONS.get(p.nearest_subway)  # subway_stations.csv 가 없으면 None
    return c


def compose_answer(q: str, r: RetrievalResult) -> str:
    """규칙 기반 답변: 조건 라벨 + 결과 수 + 못 거른 조건·데이터에 없는 낱말 안내. 장소 이름·요금은 넣지 않는다(카드가 보여 줌)."""
    notes = " ".join(r.notes)
    tail = f" {notes}" if notes else ""
    cond = ", ".join(v for _, v in r.filters.labels())
    if r.reason == "empty_input":
        return "질문을 입력해 주세요."
    if r.reason == "no_letters":
        return "질문을 이해하지 못했어요. 가고 싶은 곳이나 지역을 글자로 입력해 주세요."
    if r.reason == "outside_seoul":
        return f"서울 안의 장소만 안내할 수 있어요. ‘{r.outside}’ 같은 서울 밖 지역은 서울시 공공데이터에 없어요."
    if r.reason == "unknown_terms":
        words = ", ".join(f"‘{w}’" for w in r.unknown)
        return f"말씀하신 {words} 관련 장소는 서울시 공공데이터에서 찾지 못했어요. 다른 말로 물어봐 주세요."
    if r.reason == "unsupported_only":
        return f"{notes} 지역이나 장소 종류를 함께 말해 주세요."
    if r.reason == "no_keyword_match":
        words = ", ".join(f"‘{w}’" for w in r.unknown)
        where = f"{cond} 조건에서는 " if cond else ""
        return f"{where}{words} 관련 장소를 찾지 못했어요. 조건을 넓혀서 다시 물어봐 주세요."
    if r.reason == "low_similarity":
        return f"말씀하신 곳은 서울시 공공데이터에서 찾지 못했어요. 지역이나 장소 종류를 바꿔 다시 물어봐 주세요.{tail}"
    if not r.places:
        return f"조건에 맞는 장소를 찾지 못했어요. 지역이나 조건을 조금 넓혀서 다시 물어봐 주세요.{tail}"
    head = f"{cond} 조건으로 " if cond else ""
    more = (f" (조건에 맞는 곳은 모두 {r.total_matched}곳이에요.)"
            if r.filters.labels() and r.total_matched > len(r.places) and not r.filters.open_on else "")
    return f"{head}{len(r.places)}곳을 골랐어요. 질문과 잘 맞는 곳부터 보여드려요.{more}{tail}"


@app.get("/api/meta")
def meta():
    return {
        "total": len(PLACES),
        "districts": len({p.district for p in PLACES}),
        "categories": Counter(p.category for p in PLACES).most_common(),
        "sources": Counter(p.source for p in PLACES).most_common(),
        "retriever": RETRIEVER.name,
        "llm": {"provider": llm.PROVIDER, "model": llm.MODEL, "available": llm.available()},
    }


class ExplainIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    route: dict | None = None
    ids: list[str] = Field(default_factory=list, max_length=12)
    conditions: list[str] = Field(default_factory=list, max_length=12)
    notes: list[str] = Field(default_factory=list, max_length=12)


@app.post("/api/explain")
def explain(body: ExplainIn):
    """카드가 먼저 뜬 뒤 프론트가 따로 부른다. 카드(장소 id)만 근거로 LLM 설명을 만들고 근거 검사 결과를 함께 준다."""
    places = [BY_ID[i] for i in body.ids if i in BY_ID]
    r = llm.explain(body.message, places, body.conditions, body.notes, ALL_NAMES, route=body.route)
    d = r.to_dict()
    d.get("grounded_check", {}).pop("raw", None)
    return d


# ---------------- 길찾기 ----------------
def _resolve(text: str):
    """길찾기 출발·도착 글자를 역 또는 장소로 해석한다."""
    g = route.graph()
    t = re.sub(r"^서울시?\s+", "", (text or "").strip())  # '서울 숭례문' 의 '서울 ' 만 뗀다 ('서울역'은 그대로)
    if not t:
        return None
    a = RETRIEVER.an if hasattr(RETRIEVER, "an") else None
    if a and a.analyze(t).outside:
        return {"kind": "outside", "label": t}
    st = route.norm_station(t)
    if g and st in g.lines_of:
        lat, lng = g.coords.get(st, (None, None))
        return {"kind": "station", "label": st + "역", "station": st, "lat": lat, "lng": lng}
    # 장소 이름: 정확히 같음 > 이름에 포함 > 질문이 이름을 포함 > 의미 검색 1위
    core = re.sub(r"\s+", "", t)
    plain = lambda n: re.sub(r"\s+", "", re.sub(r"\(.*?\)", "", n))  # '숭례문(남대문)' -> '숭례문'
    exact = [p for p in PLACES if plain(p.name) == core or re.sub(r"\s+", "", p.name) == core]
    part = sorted((p for p in PLACES if core in re.sub(r"\s+", "", p.name)), key=lambda p: len(p.name))
    rev = sorted((p for p in PLACES if len(p.name) >= 2 and re.sub(r"\s+", "", re.sub(r"\(.*?\)", "", p.name)) in core),
                 key=lambda p: -len(p.name))
    if not exact and (t.endswith("역") or st in ALL_STATIONS):
        # 예: 9호선 신논현역, 공항철도 마곡나루역 — 그래프(1~8호선)에 없는 역은 장소로 억지로 바꾸지 않는다
        return {"kind": "station_unknown", "label": st + "역"}
    cand = exact or part or rev
    if not cand:
        r = RETRIEVER.retrieve(t, k=1)
        # 의미 검색 1위는 그 낱말이 실제로 들어간 곳일 때만 쓴다 (엉뚱한 장소로 길을 안내하지 않도록)
        cand = [p for p in r.places if core in re.sub(r"\s+", "", RETRIEVER.an.text.get(p.id, "") if hasattr(RETRIEVER, "an") else p.name)]
    if cand:
        p = cand[0]
        return {"kind": "place", "label": re.sub(r"\(.*?\)", "", p.name).strip() or p.name, "place": p, "lat": p.lat, "lng": p.lng}
    if t.endswith("역"):
        return {"kind": "station_unknown", "label": t}
    return None


def _map_links(o, d):
    """카카오맵·네이버지도 웹 길찾기 링크 (좌표 기반).
    카카오: map.kakao.com/link/by/traffic/출발이름,위도,경도/도착이름,위도,경도 (대중교통 탭), 출발 없으면 link/to/…
    네이버: index.nhn?slng=…&menu=route&pathType=1 → 네이버가 새 지도 길찾기(대중교통) 주소로 301 이동"""
    links = {}
    if d and d.get("lat"):
        to = f"{quote(d['label'])},{d['lat']},{d['lng']}"
        if o and o.get("lat"):
            # by/traffic: 출발·도착이 채워진 대중교통 길찾기 탭으로 열림 (브라우저에서 확인)
            links["kakao"] = f"https://map.kakao.com/link/by/traffic/{quote(o['label'])},{o['lat']},{o['lng']}/{to}"
            links["naver"] = (f"https://map.naver.com/index.nhn?slng={o['lng']}&slat={o['lat']}&stext={quote(o['label'])}"
                              f"&elng={d['lng']}&elat={d['lat']}&etext={quote(d['label'])}&menu=route&pathType=1")
        else:
            links["kakao"] = f"https://map.kakao.com/link/to/{to}"
            links["naver"] = f"https://map.naver.com/index.nhn?elng={d['lng']}&elat={d['lat']}&etext={quote(d['label'])}&menu=route&pathType=1"
    return links


def _search_links(name: str):
    """좌표가 없는 역: 지도 앱 검색 링크."""
    return {"kakao": f"https://map.kakao.com/?q={quote(name)}", "naver": f"https://map.naver.com/p/search/{quote(name)}"}


def route_answer(msg: str):
    """길찾기 질문이면 응답 dict, 아니면 None."""
    pr = route.parse_route(msg)
    if not pr:
        return None
    o_txt, d_txt = pr
    g = route.graph()
    d = _resolve(d_txt)
    o = _resolve(o_txt) if o_txt else None
    places = [d["place"]] if d and d.get("place") else []
    rt, note = None, ""
    if not d:
        text = f"도착지 ‘{d_txt}’를 서울시 공공데이터에서 찾지 못했어요. 장소나 역 이름을 다시 확인해 주세요."
    elif d["kind"] == "outside":
        text = f"서울 안의 장소만 안내할 수 있어요. ‘{d['label']}’은(는) 서울시 공공데이터에 없어요."
    elif d["kind"] == "station_unknown":
        text = (f"‘{d['label']}’은(는) 아직 길찾기 데이터에 없는 노선의 역이에요(지금은 서울교통공사 1~8호선만 있어요). "
                f"아래 지도 앱 링크로 확인해 주세요.")
    else:
        dest_opts = [(d["station"], 0)] if d["kind"] == "station" else (g.nearest(d["lat"], d["lng"], 3, 1500) if g else [])
        if o_txt and (not o or o["kind"] in ("outside", "station_unknown")):
            why = "서울 밖이라" if o and o["kind"] == "outside" else "아직 길찾기 데이터에 없는 노선의 역이라(지금은 서울교통공사 1~8호선만 있어요)"
            text = f"출발지 ‘{o['label'] if o else o_txt}’는 {why} 경로를 계산하지 못했어요. 아래 지도 앱 링크로 확인해 주세요."
        elif o and g and dest_opts:
            o_station = o["station"] if o["kind"] == "station" else (g.nearest(o["lat"], o["lng"], 1, 1500) or [(None, 0)])[0][0]
            rt = route.build_route(g, o_station, dest_opts, o["label"], d["label"]) if o_station else None
            if rt and o["kind"] == "place":
                rt.origin_walk_m = int(g.nearest(o["lat"], o["lng"], 1, 1500)[0][1])
            if rt:
                legs = " → ".join(f"{l.line}호선 {l.board}역에서 {l.alight}역까지 {l.stops}개 역" for l in rt.legs)
                walk = f" 내려서 {d['label']}까지 걸어서 약 {rt.walk_m}m(약 {rt.walk_min}분)," if d["kind"] == "place" and rt.walk_m else ""
                text = (f"{o['label']}에서 {d['label']}까지 지하철 경로(추정)예요: {legs}. "
                        f"환승 {rt.transfers}번, 열차 약 {rt.ride_min}분,{walk} 모두 약 {rt.total_min}분이에요. "
                        f"실제 시간은 배차 간격·환승 거리에 따라 달라요.")
                note = f"길찾기 계산 결과(추정): {legs}. 환승 {rt.transfers}번, 열차 약 {rt.ride_min}분, 도보 약 {rt.walk_min}분, 모두 약 {rt.total_min}분."
            else:
                text = f"{o['label']}에서 {d['label']}까지 서울교통공사 1~8호선만으로 가는 경로를 찾지 못했어요. 아래 지도 앱 링크로 확인해 주세요."
        elif d["kind"] == "place" and dest_opts:
            st, m = dest_opts[0]
            text = (f"‘{d['label']}’에서 가까운 역은 {st}역(직선 약 {int(m)}m, 도보 약 {max(1, round(m / 67))}분)이에요. "
                    f"출발지를 함께 말해 주시면 지하철 경로를 찾아 드려요. (예: ‘중화역에서 {d['label']} 가는 법’)")
        else:
            text = f"‘{d['label']}’ 위치는 찾았지만 가까운 1~8호선 역이 없어 경로를 계산하지 못했어요. 아래 지도 앱 링크로 확인해 주세요."
    flt = [{"label": "길찾기", "value": f"{o['label'] if o else (o_txt or '출발지 없음')} → {d['label'] if d else d_txt}"}]
    return {
        "answer": text,
        "filters": flt,
        "places": [card(p) for p in places],
        "total_matched": len(places),
        "sources": sorted({p.source for p in places}),
        "retriever": RETRIEVER.name,
        "reason": None if places or rt else "route_unresolved",
        "similarity": [],
        "notes": [note] if note else [],
        "route": rt.to_dict() | {"origin_walk_m": getattr(rt, "origin_walk_m", 0)} if rt else None,
        "links": _map_links(o, d) if d and d.get("lat") else (_search_links(d["label"]) if d and d["kind"] == "station_unknown" else {}),
    }


@app.post("/api/chat")
def chat(body: ChatIn):
    msg = body.message.strip()
    ra = route_answer(msg) if msg else None
    if ra:
        return ra
    if not msg:
        r = RetrievalResult(places=[], filters=Filters(), total_matched=0, reason="empty_input")
    else:
        r = RETRIEVER.retrieve(msg, k=body.k)
    return {
        "answer": compose_answer(body.message, r),
        "filters": [{"label": a, "value": b} for a, b in r.filters.labels()],
        "places": [card(p) for p in r.places],
        "total_matched": r.total_matched,
        "sources": sorted({p.source for p in r.places}),
        "retriever": RETRIEVER.name,
        "reason": r.reason,
        "similarity": r.sims,
        "notes": r.notes,
    }


@app.get("/api/places/{pid}")
def place(pid: str):
    p = BY_ID.get(pid)
    if not p:
        raise HTTPException(404, "장소를 찾을 수 없어요")
    return card(p) | {"document": p.to_document()}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
