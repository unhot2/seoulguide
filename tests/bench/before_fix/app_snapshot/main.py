"""서울시 안내도우미 API 서버.

실행 (프로젝트 루트에서):
    uvicorn app.main:app --reload
브라우저: http://127.0.0.1:8000
"""
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .places import load_places, load_stations
from .retriever import Filters, KeywordRetriever, RetrievalResult

ROOT = Path(__file__).resolve().parent.parent

PLACES = load_places()
BY_ID = {p.id: p for p in PLACES}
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

app = FastAPI(title="서울시 안내도우미")


@app.middleware("http")
async def utf8_json(request, call_next):
    # PowerShell 등에서 한글이 깨지지 않도록 JSON 응답에 charset 명시
    resp = await call_next(request)
    if resp.headers.get("content-type") == "application/json":
        resp.headers["content-type"] = "application/json; charset=utf-8"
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
    }


@app.post("/api/chat")
def chat(body: ChatIn):
    msg = body.message.strip()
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
    }


@app.get("/api/places/{pid}")
def place(pid: str):
    p = BY_ID.get(pid)
    if not p:
        raise HTTPException(404, "장소를 찾을 수 없어요")
    return card(p) | {"document": p.to_document()}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
