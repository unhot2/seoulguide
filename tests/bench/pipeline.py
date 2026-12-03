"""벤치마크용 검색 파이프라인.

서비스(app/)의 질문 분석·조건 필터·'없음' 판정 층(QueryAnalyzer)을 그대로 쓰고,
순위 매기는 부분(ranker)만 바꿔 끼워 방식끼리 공정하게 비교한다. 기능 끄기(ablation) 플래그도 여기서 준다.
서비스 코드와 data/vectordb 는 읽기만 한다.
"""
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.places import Place, load_places  # noqa: E402
from app.retriever import COMMON_DF, Filters, QueryAnalyzer  # noqa: E402

K = 4


def info_rank(p: Place):
    info = bool(p.hours) + bool(p.fee) + bool(p.description)
    return (-info, p.nearest_subway_m if p.nearest_subway_m is not None else 99999)


# ---------------- ranker ----------------
class KeywordRanker:
    """① 서비스의 KeywordRetriever 와 같은 순위: 핵심어 가산점 -> 정보 채움 -> 역 거리."""
    name = "키워드 조건 검색"
    dense = False

    def __init__(self, an):
        self.an = an

    def rank(self, a, cands):
        return sorted(cands, key=lambda p: (-self.an.keyword_bonus(p, a), *info_rank(p)))


class BM25Ranker:
    """② BM25 (kiwipiepy 형태소 토큰). 문서 = 서비스 vector DB 와 같은 to_document() 텍스트."""
    name = "BM25 (kiwi 형태소)"
    dense = False

    def __init__(self, places):
        from bm25_tok import tokenize
        from rank_bm25 import BM25Okapi
        self.tok = tokenize
        self.idx = {p.id: i for i, p in enumerate(places)}
        self.bm = BM25Okapi([tokenize(p.to_document()) for p in places])

    def scores(self, a):
        return self.bm.get_scores(self.tok(a.text))

    def rank(self, a, cands):
        s = self.scores(a)
        return sorted(cands, key=lambda p: (-s[self.idx[p.id]], *info_rank(p)))


class DenseRanker:
    """③④ 벡터 검색: 코사인 유사도 + 서비스와 같은 핵심어 가산점. 하한선은 조건 거르기 전 전체 1위 유사도에 건다."""
    dense = True

    def __init__(self, name, places, an, emb, encode, min_sim, gap, card_min):
        self.name, self.an, self.encode = name, an, encode
        self.idx = {p.id: i for i, p in enumerate(places)}
        self.emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        self.min_sim, self.gap, self.card_min = min_sim, gap, card_min
        self._q = {}

    def qvec(self, text):
        if text not in self._q:
            v = np.asarray(self.encode(text), dtype=np.float32)
            self._q[text] = v / (np.linalg.norm(v) + 1e-12)
        return self._q[text]

    def sims(self, a):
        return self.emb @ self.qvec(a.text)

    def global_top(self, a):
        return float(self.sims(a).max())

    def rank_scored(self, a, cands):
        s = self.sims(a)
        out = [(float(s[self.idx[p.id]]) + self.an.keyword_bonus(p, a), float(s[self.idx[p.id]]), p) for p in cands]
        out.sort(key=lambda x: -x[0])
        return out

    def rank(self, a, cands):
        return [p for _, _, p in self.rank_scored(a, cands)]


class HybridRanker:
    """⑥ BM25 순위와 벡터(e5) 순위를 RRF(k=60)로 합침. 하한선은 e5 와 같은 값."""
    name = "하이브리드 (BM25+e5, RRF)"
    dense = True

    def __init__(self, bm25, dense, k=60):
        self.bm, self.dn, self.k = bm25, dense, k

    @property
    def min_sim(self):
        return self.dn.min_sim

    @property
    def gap(self):
        return self.dn.gap

    @property
    def card_min(self):
        return self.dn.card_min

    def global_top(self, a):
        return self.dn.global_top(a)

    def rank_scored(self, a, cands):
        rb = {p.id: i for i, p in enumerate(self.bm.rank(a, cands))}
        dsc = self.dn.rank_scored(a, cands)
        rd = {p.id: i for i, (_, _, p) in enumerate(dsc)}
        sim = {p.id: s for _, s, p in dsc}
        out = [(1 / (self.k + rb[p.id] + 1) + 1 / (self.k + rd[p.id] + 1), sim[p.id], p) for p in cands]
        out.sort(key=lambda x: -x[0])
        return out

    def rank(self, a, cands):
        return [p for _, _, p in self.rank_scored(a, cands)]


# ---------------- pipeline ----------------
@dataclass
class Flags:
    filters: bool = True        # 조건 필터 (자치구·카테고리·무료·역·거리·요일)
    keyword_check: bool = True  # 핵심어 검사 (데이터에 없는 낱말 -> 없음, 있는 낱말로 후보 좁히기)
    threshold: bool = True      # 유사도 하한선 (벡터 방식만)
    outside: bool = True        # 서울 밖 지명 판정
    normalize: bool = True      # 오타·영어 보정


class _NoNormalize(QueryAnalyzer):
    def normalize(self, q):
        return q, []


@dataclass
class Out:
    places: list
    reason: str | None
    filters: dict = field(default_factory=dict)


class Pipeline:
    def __init__(self, places, an, an_raw, ranker, flags: Flags):
        self.places, self.ranker, self.flags = places, ranker, flags
        self.an = an if flags.normalize else an_raw

    def retrieve(self, query: str, k: int = K) -> Out:
        """서비스(app/vector_retriever.py, app/retriever.py)와 같은 순서. 플래그로 기능을 하나씩 끌 수 있다."""
        fl = self.flags
        if not query.strip():
            return Out([], "empty_input")
        a = self.an.analyze(query.strip())
        f = a.filters
        flt = {lab: val for lab, val in f.labels()}
        if not re.search(r"[가-힣A-Za-z]", a.query):
            return Out([], "no_letters", flt)
        if fl.outside and a.outside:
            return Out([], "outside_seoul", flt)
        if (fl.keyword_check and a.unknown and not f.categories and not f.indoor
                and all(self.an.df(n) >= COMMON_DF for n in a.nouns)):
            return Out([], "unknown_terms", flt)
        if a.unsupported and not f.labels() and not a.nouns:
            return Out([], "unsupported_only", flt)
        if not fl.filters:
            a = replace(a, filters=Filters())  # 조건 필터 끔: 후보를 거르지 않음 (조건 준수 기준은 원래 조건으로 잰다)
        cands = self.an.candidates(a.filters) if fl.filters else list(self.places)
        if fl.keyword_check and a.nouns:
            kw, f2, _ = self.an.keyword_candidates(a, cands)
            if not kw:
                return Out([], "no_keyword_match", flt)
            if f2:
                a = replace(a, filters=f2)
            cands = kw
        if not cands:
            return Out([], "no_match", flt)
        if not a.text:
            return Out(sorted(cands, key=info_rank)[:k], None, flt)
        r = self.ranker
        if r.dense and fl.threshold:
            if not a.nouns and r.global_top(a) < r.min_sim:  # 서비스와 같음: 핵심어가 있으면 하한선을 걸지 않음
                return Out([], "low_similarity", flt)
            sc = r.rank_scored(a, cands)
            top = max(s for _, s, _ in sc)
            keep = [p for _, s, p in sc if s >= max(top - r.gap, r.card_min)][:k]
            return Out(keep, None if keep else "low_similarity", flt)
        return Out(r.rank(a, cands)[:k], None, flt)


# ---------------- 조립 ----------------
# 서비스 값 (app/vector_retriever.py) — e5 는 서비스와 같은 값을 쓰고, ko 는 dev 로 정한다
E5_DEFAULT = dict(min_sim=0.83, gap=0.05, card_min=0.78)


def build(ko_params=None, e5_params=None):
    import chromadb
    from app.embedding import embed_query
    places = load_places()
    an, an_raw = QueryAnalyzer(places), _NoNormalize(places)

    def load_emb(path):
        got = chromadb.PersistentClient(path=str(path)).get_collection("places").get(include=["embeddings"])
        row = {i: n for n, i in enumerate(got["ids"])}
        e = np.asarray(got["embeddings"], dtype=np.float32)
        return np.stack([e[row[p.id]] for p in places])

    e5 = DenseRanker("벡터 e5-small (서비스)", places, an, load_emb(ROOT / "data/vectordb"), embed_query,
                     **(e5_params or E5_DEFAULT))
    from sentence_transformers import SentenceTransformer
    ko_model = SentenceTransformer("jhgan/ko-sroberta-multitask")
    ko = DenseRanker("벡터 ko-sroberta", places, an, load_emb(ROOT / "data/vectordb_ko"),
                     lambda t: ko_model.encode([t], normalize_embeddings=True)[0],
                     **(ko_params or dict(min_sim=-1.0, gap=9.0, card_min=-1.0)))
    bm = BM25Ranker(places)
    kwr = KeywordRanker(an)
    hy = HybridRanker(bm, e5)
    return places, an, an_raw, {"keyword": kwr, "bm25": bm, "e5": e5, "ko": ko, "hybrid": hy}
