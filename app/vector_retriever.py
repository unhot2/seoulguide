"""로컬 vector DB(Chroma) 검색기.

질문에서 뽑은 조건(자치구·동, 카테고리, 무료, 역, 거리, 요일)으로 후보를 먼저 거르고,
핵심어가 있으면 그 낱말이 들어간 곳으로 좁힌 뒤, 그 안에서 질문 문장과 의미가 가까운 장소를 찾는다.
임베딩은 시작할 때 Chroma 에서 한 번 읽어 메모리에 두고 코사인 유사도를 직접 계산한다(2천여 건이라 충분히 빠름).
"""
from dataclasses import replace
from pathlib import Path

import chromadb
import numpy as np

from .embedding import MODEL_NAME, embed_query
from .places import Place
from .retriever import QueryAnalyzer, RetrievalResult

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = ROOT / "data/vectordb"

# 의미 유사도 하한선 (multilingual-e5-small, 'query:'/'passage:' 접두어, 코사인).
# 하한선은 조건으로 거르기 전 '전체 장소' 중 1위 유사도에 건다. 조건으로 좁힌 뒤의 1위는 후보가 적어
# 정상 질문도 0.80 대로 내려가기 때문이다(예: '중구 전통시장' 0.808, '동대문구 시장 역 근처' 0.815).
# tests/eval_chat.py 질문으로 잰 전체 1위 유사도:
#   A/B 정상 질문 18개  0.839 ~ 0.877 (최저 '실내' 0.839, '조용히 읽을' 0.844)
#   추가 정상 질문 10개 0.854 ~ 0.902 (N서울타워, 경복궁, 서울숲 …)
#   C 데이터에 없는 것   0.826 ~ 0.890 (스키장 0.826, 수영장 0.838, 에펠탑 0.859, 디즈니랜드 0.866)
#   D 영어 원문          0.823
# e5 는 유사도가 0.80~0.90 에 몰려 있어 하한선만으로는 '없는 것'을 가려내지 못한다. 그래서 하한선은
# 정상 질문 최저값(0.839)보다 조금 낮게 잡아 A/B 를 막지 않게 하고, 나머지는 핵심어 검사(retriever.py)로 거른다.
MIN_SIM = 0.83
# 카드별 하한선: 조건 안 1위보다 CARD_GAP 넘게 낮거나 CARD_MIN 보다 낮은 카드는 뺀다.
# (조건 안 정상 카드는 대개 1위와 0.03 이내, 값은 0.80 이상)
CARD_GAP = 0.05
CARD_MIN = 0.78


class VectorRetriever:
    name = f"vector DB ({MODEL_NAME.split('/')[-1]})"

    def __init__(self, places: list[Place], db_dir: Path = DB_DIR):
        self.by_id = {p.id: p for p in places}
        self.an = QueryAnalyzer(places)
        self.stations = self.an.stations
        self.col = chromadb.PersistentClient(path=str(db_dir)).get_collection("places")
        got = self.col.get(include=["embeddings"])
        self.row = {i: n for n, i in enumerate(got["ids"])}
        self.emb = np.asarray(got["embeddings"], dtype=np.float32)
        self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-12

    def retrieve(self, query: str, k: int = 4) -> RetrievalResult:
        a = self.an.analyze(query)
        f = a.filters
        pre = self.an.pre_check(a, k)
        if pre:
            return pre
        cands = [p for p in self.an.candidates(f) if p.id in self.row]
        total = len(cands)
        extra = []
        if a.nouns:
            # 핵심어가 들어간 곳으로 좁힘. 종류 조건 안에 없으면 종류 조건만 풀어 다시 찾는다 (retriever.keyword_candidates)
            kw, f2, note = self.an.keyword_candidates(a, cands)
            kw = [p for p in kw if p.id in self.row]
            if not kw:
                return RetrievalResult(places=[], filters=f, total_matched=total, reason="no_keyword_match",
                                       notes=self.an.finish_notes(a), unknown=a.nouns)
            if f2:
                a = replace(a, filters=f2)
                f = f2
                extra.append(note)
            cands = kw
            total = len(kw)  # 핵심어로 좁힌 수를 '조건에 맞는 곳'으로 센다
        if total == 0:
            return RetrievalResult(places=[], filters=f, total_matched=0, reason="no_match", notes=self.an.finish_notes(a))
        notes = self.an.finish_notes(a, extra)

        if not a.text:
            # 조건만 있는 질문 ("마포구 무료 도서관"): 의미 검색·하한선 없이 정보가 잘 채워지고 역에서 가까운 순
            places = sorted(cands, key=_plain_rank)[:k]
            return RetrievalResult(places=places, filters=f, total_matched=total, notes=notes)

        qv = np.asarray(embed_query(a.text), dtype=np.float32)
        best = float((self.emb @ qv).max())  # 조건 없이 전체에서 1위
        # 하한선은 '데이터에 있는 핵심어'가 하나도 없을 때만 건다. 핵심어로 이미 좁혔으면 글자 근거가 있으므로
        # 의미 유사도가 낮아도 막지 않는다 ('야경' 한 낱말은 e5 유사도가 0.83 아래로 나와 정상 질문이 막혔다).
        if not a.nouns and best < MIN_SIM:
            return RetrievalResult(places=[], filters=f, total_matched=total, reason="low_similarity",
                                   notes=notes, sims=[round(best, 4)])
        sims = self.emb[[self.row[p.id] for p in cands]] @ qv
        scored = sorted(((float(s) + self.an.keyword_bonus(p, a), float(s), p) for s, p in zip(sims, cands)),
                        key=lambda x: -x[0])
        top = max(s for _, s, _ in scored)
        keep = [(s, p) for _, s, p in scored if s >= max(top - CARD_GAP, CARD_MIN)][:k]
        if not keep:
            return RetrievalResult(places=[], filters=f, total_matched=total, reason="low_similarity",
                                   notes=notes, sims=[round(top, 4)])
        return RetrievalResult(places=[p for _, p in keep], filters=f, total_matched=total,
                               notes=notes, unknown=a.unknown, sims=[round(s, 4) for s, _ in keep])


def _plain_rank(p: Place):
    info = bool(p.hours) + bool(p.fee) + bool(p.description)
    return (-info, p.nearest_subway_m if p.nearest_subway_m is not None else 99999)
