"""BM25 용 한국어 토큰화 (kiwipiepy 형태소 분석: 명사·동사/형용사 어간·외국어·숫자)."""
from functools import lru_cache

from kiwipiepy import Kiwi

_kiwi = Kiwi()
KEEP = ("NN", "VV", "VA", "SL", "SN", "XR", "MAG")


@lru_cache(maxsize=4096)
def tokenize(text: str) -> list[str]:
    out = []
    for t in _kiwi.tokenize(text):
        if t.tag.startswith(KEEP):
            out.append(t.form.lower())
    return out
