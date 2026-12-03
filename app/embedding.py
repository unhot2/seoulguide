"""임베딩 모델. 한국어가 되는 다국어 모델을 쓴다 (첫 실행 때 Hugging Face 에서 내려받아 캐시).

EMBED_MODEL=hash 로 두면 인터넷 없이 도는 글자 n-gram 해시 임베딩을 쓴다.
의미 검색 품질은 낮지만 파이프라인 점검용으로 쓸 수 있다.
"""
import hashlib
import math
import os
from functools import lru_cache

MODEL_NAME = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-small")


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def _prefix(kind: str, texts: list[str]) -> list[str]:
    # e5 계열은 "query: " / "passage: " 접두어를 붙여야 성능이 나온다
    return [f"{kind}: {t}" for t in texts] if "e5" in MODEL_NAME else texts


def _hash_vec(t: str, dim: int = 512) -> list[float]:
    v = [0.0] * dim
    t = t.replace(" ", "")
    for n in (2, 3):
        for i in range(len(t) - n + 1):
            h = int(hashlib.md5(t[i:i + n].encode()).hexdigest()[:8], 16)
            v[h % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def embed_passages(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    if MODEL_NAME == "hash":
        return [_hash_vec(t) for t in texts]
    return _model().encode(_prefix("passage", texts), batch_size=batch_size, normalize_embeddings=True,
                           show_progress_bar=True).tolist()


def embed_query(text: str) -> list[float]:
    if MODEL_NAME == "hash":
        return _hash_vec(text)
    return _model().encode(_prefix("query", [text]), normalize_embeddings=True)[0].tolist()
