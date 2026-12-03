"""장소 검색기.

질문 분석(QueryAnalyzer)은 두 검색기가 함께 쓴다.
- 조건(자치구·동, 카테고리, 무료, 역, 거리, 여는 요일)을 뽑아 후보를 거르고
- 조건으로 쓰고 남은 낱말 중 '핵심어'(명사)가 데이터에 있는지 보고,
- 서울 밖 지명, 아직 못 거르는 조건(가격·시간), 오타·영어 지명 보정을 기록해 답변에서 밝힌다.

KeywordRetriever 는 vector DB 가 없을 때 쓰는 키워드 검색, VectorRetriever(vector_retriever.py)는 의미 검색이다.
"""
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .places import Place, strip_html

DISTRICTS = [
    "강남구", "강동구", "강북구", "강서구", "관악구", "광진구", "구로구", "금천구", "노원구", "도봉구",
    "동대문구", "동작구", "마포구", "서대문구", "서초구", "성동구", "성북구", "송파구", "양천구", "영등포구",
    "용산구", "은평구", "종로구", "중구", "중랑구",
]

# 질문 속 낱말 -> places.csv category
# '명소'·'야경'은 한 카테고리로 묶이지 않아서(N서울타워는 문화시설, 분수는 볼거리 …) 필터로 쓰지 않고 의미 검색에 맡긴다.
CATEGORY_WORDS = {
    "박물관": "박물관", "기념관": "박물관",
    "미술관": "전시", "갤러리": "전시", "전시": "전시",
    "시장": "시장", "전통시장": "시장",
    "도서관": "도서관",
    "공원": "공원", "산책": "공원",
    "공연": "공연", "극장": "공연", "공연장": "공연",
    "문화유산": "문화유산", "미래유산": "문화유산", "유적": "문화유산",
    "거리": "거리/상권", "골목": "거리/상권", "상권": "거리/상권",
    "볼거리": "볼거리",
    "문화시설": "문화시설",
}
INDOOR = {"박물관", "전시", "도서관", "공연", "문화시설"}
WEEKDAYS = ["월", "화", "수", "목", "금", "토", "일"]

# 영어 질문 보정 (간단한 낱말만)
EN_DISTRICTS = {
    "gangnam": "강남구", "gangdong": "강동구", "gangbuk": "강북구", "gangseo": "강서구", "gwanak": "관악구",
    "gwangjin": "광진구", "guro": "구로구", "geumcheon": "금천구", "nowon": "노원구", "dobong": "도봉구",
    "dongdaemun": "동대문구", "dongjak": "동작구", "mapo": "마포구", "seodaemun": "서대문구", "seocho": "서초구",
    "seongdong": "성동구", "seongbuk": "성북구", "songpa": "송파구", "yangcheon": "양천구",
    "yeongdeungpo": "영등포구", "yongsan": "용산구", "eunpyeong": "은평구", "jongno": "종로구",
    "jung": "중구", "junggu": "중구", "jungnang": "중랑구",
}
EN_WORDS = {
    "museums": "박물관", "museum": "박물관", "galleries": "미술관", "gallery": "미술관", "art": "미술관",
    "parks": "공원", "park": "공원", "library": "도서관", "libraries": "도서관", "market": "시장", "markets": "시장",
    "theater": "공연장", "theatre": "공연장", "concert": "공연", "free": "무료", "near": "근처",
}
EN_STOP = {"in", "at", "the", "a", "an", "of", "near", "seoul", "gu", "district", "best", "good", "place", "places", "to", "for"}

# 서울 밖 지명: 데이터가 서울시 공공데이터뿐이라 안내만 한다
OUTSIDE = ["부산", "해운대", "광안리", "대구", "인천", "광주", "대전", "울산", "세종시", "제주", "서귀포", "경기도",
           "수원", "성남", "분당", "판교", "일산", "고양시", "용인", "부천", "안양", "파주", "가평", "춘천", "강릉",
           "속초", "전주", "경주", "여수", "강원도", "충청", "전라", "경상"]

# 아직 거를 수 없는 조건 (패턴, 안내 문구)
UNSUPPORTED = [
    (re.compile(r"24\s?시간|(밤|야간|새벽|늦게|늦은\s?시간)\S{0,4}\s?(여는|열|운영|까지|문)|\d{1,2}\s?시\s?(까지|이후|이전|넘어서?|부터|에)"),
     "운영 시간(몇 시까지·종일·야간)"),
    (re.compile(r"\d[\d,]*\s?(만|천)?\s?원|비싼|저렴한?|싼\s?곳"), "요금 금액"),
]

FILLER = re.compile(
    r"추천\s?(해\s?줘|해\s?주세요|좀)?|알려\s?(줘|주세요)|찾아\s?(줘|주세요)|어디(야|있어|가)?|있을까|있어\??|"
    r"가\s?볼\s?만한|갈\s?만한|볼\s?만한|가기\s?좋은|좋은\s?곳|구경\s?(할|하기|가기)?|만한|싶은|싶어|가볼|곳|좀|쪽|근처|주변|부근|"
    r"역에서|지하철|가까운|가깝고|가까우면|가까이|도보|걸어서|무료로?|공짜로?|"
    r"[월화수목금토일]요일[에도]*\s?(여는|열린|운영하는|가능한|하는)?|오늘|내일|주말|평일|"
    r"비\s?(오는|와서|내리는)\s?날?|우천\s?시?|넘는|넘어가는|이상|이하|미만"
)
PARTICLES = ["에서", "으로", "이랑", "하고", "까지", "부터", "은", "는", "이", "가", "을", "를", "에", "의", "도", "로", "랑", "와", "과"]

# 핵심어(장소를 가려낼 명사)로 보지 않는 낱말: 누구와·무엇을 묻는지만 말하는 일반어
GENERIC = {
    "서울", "장소", "정보", "맛집", "입장료", "요금", "가격", "운영시간", "시간", "위치", "주소", "전화번호", "휴관일",
    "아이", "아이들", "어린이", "가족", "부모님", "친구", "연인", "혼자", "데이트", "사람", "처음", "이번", "하루",
    "코스", "일정", "날씨", "점심", "저녁", "숙소", "주차", "명소", "실내", "야외", "구경", "여기", "거기", "요즘",
}
# 동사·부사처럼 끝나는 낱말은 핵심어에서 뺀다 (산책하기, 조용히, 있는 …)
VERBISH = ("히", "하기", "할", "하는", "하게", "한", "있는", "있을", "없는", "좋은", "싶은", "는", "을", "던", "면", "고",
           "요", "다", "게", "데요", "까요", "서", "지", "거나", "나", "도록", "려고", "면서", "는데")


def _strip_particle(w: str) -> str:
    for pt in PARTICLES:
        if w.endswith(pt) and len(w) - len(pt) >= 2:
            return w[: -len(pt)]
    return w


def _josa(w: str, with_batchim: str, without: str) -> str:
    """받침에 맞는 조사. 으로/로 는 ㄹ 받침이면 '로'."""
    c = ord(w[-1]) - 0xAC00
    if not 0 <= c < 11172:
        return without
    jong = c % 28
    if with_batchim == "으로" and jong == 8:
        return "로"
    return with_batchim if jong else without


def _edit1(a: str, b: str) -> bool:
    """편집 거리가 정확히 1 이하인지 (같은 길이 1글자 다름, 또는 1글자 더하기·빼기)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = (a, b) if len(a) < len(b) else (b, a)
    return any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def _closed_on(p: Place, day: str) -> bool:
    c = p.closed_days
    return bool(re.search(rf"(매주|매).{{0,6}}{day}(요일)?", c)) or bool(re.search(rf"[,\s·?]{day}(요일)?(,|$|\s)", c)) or c.startswith(day)


@dataclass
class Filters:
    district: str | None = None
    dong: str | None = None          # '성수동' 처럼 동 이름으로 지역을 말한 경우 (district 는 그 동이 속한 구)
    categories: list[str] = field(default_factory=list)
    free: bool = False
    station: str | None = None
    max_subway_m: int | None = None
    indoor: bool = False
    open_on: str = ""                # 여는 요일들, 예: "월", "토일"

    def labels(self) -> list[tuple[str, str]]:
        out = []
        if self.dong: out.append(("동", f"{self.dong}({self.district})"))
        elif self.district: out.append(("자치구", self.district))
        if self.categories: out.append(("카테고리", ", ".join(self.categories)))
        if self.free: out.append(("요금", "무료"))
        if self.station: out.append(("역", self.station))
        if self.max_subway_m: out.append(("역까지", f"{self.max_subway_m}m 이내"))
        if self.open_on: out.append(("여는 날", "·".join(self.open_on) + "요일"))
        if self.indoor and not self.categories: out.append(("", "실내"))
        return out


@dataclass
class RetrievalResult:
    places: list[Place]
    filters: Filters
    total_matched: int
    # 결과가 없을 때 이유: empty_input / outside_seoul / unsupported_only / unknown_terms / no_keyword_match / low_similarity / no_match
    reason: str | None = None
    notes: list[str] = field(default_factory=list)   # 답변에 덧붙일 안내 (보정, 못 거른 조건, 데이터에 없는 낱말)
    unknown: list[str] = field(default_factory=list)
    outside: str | None = None
    sims: list[float] = field(default_factory=list)  # 카드별 순수 의미 유사도 (vector 검색일 때)


@dataclass
class Analysis:
    query: str                 # 영어·오타를 고친 질문
    filters: Filters
    text: str                  # 의미 검색에 넣을 문장
    words: list[str]           # 가산점용 낱말
    nouns: list[str]           # 데이터에 있는 핵심어 (후보를 이 낱말이 들어간 곳으로 좁힘)
    unknown: list[str]         # 데이터 전체에 한 번도 안 나오는 핵심어
    notes: list[str]
    unsupported: list[str]
    outside: str | None


class QueryAnalyzer:
    def __init__(self, places: list[Place]):
        self.places = places
        self.stations = {p.nearest_subway for p in places if p.nearest_subway}
        self.text = {p.id: f"{p.name} {p.sub_category} {strip_html(p.description)} {p.address}" for p in places}
        self.corpus = "\n".join(self.text.values())
        self.names = {p.name for p in places if len(p.name) >= 3}
        # 주소의 '○○동' -> 가장 많이 나오는 자치구
        cnt: dict[str, Counter] = defaultdict(Counter)
        for p in places:
            for m in re.finditer(r"([가-힣]{1,6}?)\d*동(?:\d+가)?(?=[\s\d,(]|$)", p.address):
                if len(m.group(1)) >= 2:
                    cnt[m.group(1) + "동"][p.district] += 1
        self.dongs = {d: c.most_common(1)[0][0] for d, c in cnt.items()}

    # ---- 질문 다듬기 ----
    def normalize(self, q: str) -> tuple[str, list[str]]:
        notes = []
        t = q
        for en, ko in EN_DISTRICTS.items():
            t2 = re.sub(rf"\b{en}(-gu)?\b", ko, t, flags=re.I)
            if t2 != t:
                notes.append(f"‘{en.capitalize()}’를 ‘{ko}’{_josa(ko, '으로', '로')} 알아들었어요.")
                t = t2
        for en, ko in EN_WORDS.items():
            t = re.sub(rf"\b{en}\b", ko, t, flags=re.I)
        t = re.sub(r"\b[A-Za-z]+\b", lambda m: " " if m.group(0).lower() in EN_STOP else m.group(0), t)
        # 오타 보정: 데이터에 없는 낱말이 자치구·카테고리 낱말과 한 글자만 다르면 고친다
        for raw in re.findall(r"[가-힣]{3,}", t):
            w = _strip_particle(raw)
            if w in self.corpus or w in DISTRICTS or w in CATEGORY_WORDS:
                continue
            fix = None
            if w.endswith("구"):
                fix = next((d for d in DISTRICTS if len(d) >= 3 and _edit1(w, d)), None)
            if not fix:
                fix = next((c for c in CATEGORY_WORDS if len(c) >= 3 and _edit1(w, c)), None)
            if fix:
                t = t.replace(w, fix)
                notes.append(f"‘{w}’{_josa(w, '을', '를')} ‘{fix}’{_josa(fix, '으로', '로')} 알아들었어요.")
        return t, notes

    def parse_filters(self, q: str) -> Filters:
        f = Filters()
        for d in DISTRICTS:
            if d in q or (len(d) > 2 and d[:-1] in q and d != "중구"):
                f.district = d
                break
        if not f.district:
            for dong, gu in self.dongs.items():
                if re.search(rf"{dong}(?![가-힣])|{dong}[은는이가에의을를도]", q):
                    f.dong, f.district = dong, gu
                    break
        for w, c in CATEGORY_WORDS.items():
            if w in q and c not in f.categories:
                f.categories.append(c)
        f.free = "무료" in q or "공짜" in q
        for s in sorted(self.stations, key=len, reverse=True):
            base = re.sub(r"\(.*?\)", "", s).removesuffix("역")
            if len(base) >= 2 and (s in q or f"{base}역" in q):
                f.station = s
                break
        # 특정 역을 말했으면 그 역이 가장 가까운 곳만 거르고 거리 제한은 걸지 않는다.
        # 500m 제한은 역 이름 없이 '역에서 가까운 / 역 근처 / 도보' 라고 할 때만.
        if not f.station and (re.search(r"역.{0,6}(가까|근처|도보)", q) or "가까" in q or "도보" in q):
            f.max_subway_m = 500
        f.indoor = bool(re.search(r"비\s?(오|와|내)|우천|실내|추운|더운", q))
        days = [m.group(1) for m in re.finditer(r"([월화수목금토일])요일.{0,4}(여는|열|운영|가능)", q)]
        if "주말" in q and not re.search(r"주말\S{0,3}\s?(휴관|휴무|쉬)", q):
            days += ["토", "일"]
        f.open_on = "".join(d for d in WEEKDAYS if d in days)
        return f

    def semantic_terms(self, q: str, f: Filters) -> tuple[str, list[str]]:
        """조건으로 이미 쓴 낱말(구, 동, 역, 무료, 요일 등)을 빼고 의미 검색용 문장과 낱말을 만든다.
        예) '월요일에 여는 미술관' -> ('미술관', ['미술관'])  /  '순대 맛집 골목' -> ('순대 맛집 골목', ['순대','맛집','골목'])"""
        t = q
        if f.dong:
            t = t.replace(f.dong, " ")
        if f.district:
            t = t.replace(f.district, " ").replace(f.district[:-1], " ")
        if f.station:
            base = re.sub(r"\(.*?\)", "", f.station).removesuffix("역")
            t = t.replace(f.station, " ").replace(base + "역", " ").replace(base, " ")
        for pat, _ in UNSUPPORTED:
            t = pat.sub(" ", t)
        t = FILLER.sub(" ", t)
        t = re.sub(r"[^가-힣A-Za-z0-9 ]", " ", t)
        words = []
        for w in t.split():
            w = _strip_particle(w)
            if len(w) >= 2 and w not in words:
                words.append(w)
        return " ".join(words), words

    def analyze(self, query: str) -> Analysis:
        q, notes = self.normalize(query)
        outside = None
        if not any(n in q for n in self.names):  # '부산'이 들어간 서울 장소 이름을 물은 경우는 제외
            outside = next((o for o in OUTSIDE if re.search(rf"(?<![가-힣]){o}", q)), None)
        f = self.parse_filters(q)
        unsupported = [label for pat, label in UNSUPPORTED if pat.search(q)]
        text, words = self.semantic_terms(q, f)
        nouns, unknown = [], []
        for w in words:
            if (w in GENERIC or w in CATEGORY_WORDS or w.endswith(VERBISH) or not re.fullmatch(r"[가-힣]+", w)
                    or (f.dong and w == f.dong[:-1])):
                continue
            (nouns if w in self.corpus else unknown).append(w)
        return Analysis(q, f, text, words, nouns, unknown, notes, unsupported, outside)

    # ---- 후보 거르기 ----
    def candidates(self, f: Filters) -> list[Place]:
        cands = self.places
        if f.district:
            cands = [p for p in cands if p.district == f.district]
        if f.categories:
            cands = [p for p in cands if p.category in f.categories]
        elif f.indoor:
            cands = [p for p in cands if p.category in INDOOR]
        if f.free:
            cands = [p for p in cands if p.is_free]
        if f.station:
            cands = [p for p in cands if p.nearest_subway == f.station]
        if f.max_subway_m:
            cands = [p for p in cands if p.nearest_subway_m is not None and p.nearest_subway_m <= f.max_subway_m]
        if f.open_on:
            cands = [p for p in cands if not any(_closed_on(p, d) for d in f.open_on)]
        return cands

    def keyword_bonus(self, p: Place, a: Analysis) -> float:
        """이름에 낱말이 있으면 크게, 설명에만 있으면 조금 가산. 동 이름으로 물었으면 주소에 그 동이 있는 곳 가산."""
        b = 0.0
        for w in a.words:
            if w in CATEGORY_WORDS:  # '골목', '공원' 같은 종류 낱말은 이미 필터로 썼으니 가산하지 않음
                continue
            if w in p.name:
                b += 0.10
            elif w in p.sub_category or w in p.description:
                b += 0.03
        if a.filters.dong:
            base = a.filters.dong[:-1]
            if base in p.address or base in p.name:
                b += 0.05
        return b

    def pre_check(self, a: Analysis, k: int) -> RetrievalResult | None:
        """검색 전에 결론이 나는 경우(서울 밖, 데이터에 없는 낱말뿐, 못 거르는 조건뿐)."""
        f = a.filters
        base = dict(filters=f, total_matched=0, notes=list(a.notes), unknown=a.unknown, outside=a.outside)
        if a.outside:
            return RetrievalResult(places=[], reason="outside_seoul", **base)
        has_filter = bool(f.labels())
        if a.unknown and not a.nouns and not f.categories and not f.indoor:
            return RetrievalResult(places=[], reason="unknown_terms", **base)
        if a.unsupported and not has_filter and not a.nouns:
            base["notes"].append(f"{', '.join(a.unsupported)} 조건은 아직 거를 수 없어요.")
            return RetrievalResult(places=[], reason="unsupported_only", **base)
        return None

    def finish_notes(self, a: Analysis, extra: list[str] | None = None) -> list[str]:
        notes = list(a.notes)
        if a.unknown:
            notes.append(f"{', '.join(f'‘{w}’' for w in a.unknown)} 관련 장소는 데이터에 없어요.")
        if a.unsupported:
            notes.append(f"{', '.join(a.unsupported)} 조건은 아직 거를 수 없어서 빼고 찾았어요.")
        return notes + (extra or [])


class KeywordRetriever:
    name = "키워드 조건 검색"

    def __init__(self, places: list[Place]):
        self.an = QueryAnalyzer(places)

    def retrieve(self, query: str, k: int = 4) -> RetrievalResult:
        a = self.an.analyze(query)
        pre = self.an.pre_check(a, k)
        if pre:
            return pre
        cands = self.an.candidates(a.filters)
        total = len(cands)
        if a.nouns:
            kw = [p for p in cands if any(w in self.an.text[p.id] for w in a.nouns)]
            if not kw and cands:
                return RetrievalResult(places=[], filters=a.filters, total_matched=total, reason="no_keyword_match",
                                       notes=self.an.finish_notes(a), unknown=a.nouns)
            cands = kw
            total = len(kw)

        def score(p: Place):
            hit = self.an.keyword_bonus(p, a)
            info = bool(p.hours) + bool(p.fee) + bool(p.description)  # 정보가 채워진 곳 우선
            return (-hit, -info, p.nearest_subway_m if p.nearest_subway_m is not None else 99999)

        ranked = sorted(cands, key=score)
        return RetrievalResult(places=ranked[:k], filters=a.filters, total_matched=total,
                               reason=None if ranked else "no_match", notes=self.an.finish_notes(a))
