"""비교할 설정 목록 (방식 5개 + 기능 끄기 5개)."""
from pipeline import Flags

METHODS = [
    ("① 키워드 조건 검색", "keyword", Flags()),
    ("② BM25", "bm25", Flags()),
    ("③ 벡터 e5-small (서비스)", "e5", Flags()),
    ("④ 벡터 ko-sroberta", "ko", Flags()),
    ("⑤ 하이브리드 BM25+e5 (RRF)", "hybrid", Flags()),
]
ABLATIONS = [
    ("③ 전체 (기준)", "e5", Flags()),
    ("조건 필터 끔", "e5", Flags(filters=False)),
    ("핵심어 검사 끔", "e5", Flags(keyword_check=False)),
    ("유사도 하한선 끔", "e5", Flags(threshold=False)),
    ("서울 밖 판정 끔", "e5", Flags(outside=False)),
    ("오타·영어 보정 끔", "e5", Flags(normalize=False)),
]
