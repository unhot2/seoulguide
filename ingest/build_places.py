"""서울 코스 추천용 장소 테이블 생성.

data/raw 의 공공데이터 파일들을 하나의 places 스키마로 합치고,
각 장소에서 가장 가까운 지하철역을 계산해 data/processed 에 저장한다.
실행: python3 ingest/build_places.py
"""
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
OUT.mkdir(parents=True, exist_ok=True)

SEOUL_LAT, SEOUL_LNG = (37.40, 37.72), (126.70, 127.25)


def read_csv(name):
    for enc in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(RAW / name, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(name)


def clean(s):
    """공백 정리. 결측/'홈페이지 참조' 류는 빈 문자열."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = re.sub(r"\s+", " ", str(s)).strip()
    return "" if s in {"nan", "-", "홈페이지 참조", "해당없음"} else s


def norm_name(s):
    return re.sub(r"[\s\(\)\[\]·.,/_-]", "", str(s)).lower()


def utmk_to_wgs84(x, y):
    """UTM-K(EPSG:5179) -> WGS84. pyproj 없이 역 횡메르카토르 직접 계산."""
    a, f = 6378137.0, 1 / 298.257222101  # GRS80
    k0, lon0, lat0, fe, fn = 0.9996, math.radians(127.5), math.radians(38.0), 1_000_000, 2_000_000
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)

    def mer(phi):
        return a * ((1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * phi
                    - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * np.sin(2 * phi)
                    + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * np.sin(4 * phi)
                    - (35 * e2**3 / 3072) * np.sin(6 * phi))

    m = mer(lat0) + (np.asarray(y, float) - fn) / k0
    mu = m / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
            + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
            + (151 * e1**3 / 96) * np.sin(6 * mu) + (1097 * e1**4 / 512) * np.sin(8 * mu))
    c1, t1 = ep2 * np.cos(phi1) ** 2, np.tan(phi1) ** 2
    n1 = a / np.sqrt(1 - e2 * np.sin(phi1) ** 2)
    r1 = a * (1 - e2) / (1 - e2 * np.sin(phi1) ** 2) ** 1.5
    d = (np.asarray(x, float) - fe) / (n1 * k0)
    lat = phi1 - (n1 * np.tan(phi1) / r1) * (
        d**2 / 2 - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * ep2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * ep2 - 3 * c1**2) * d**6 / 720)
    lng = lon0 + (d - (1 + 2 * t1 + c1) * d**3 / 6
                  + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * ep2 + 24 * t1**2) * d**5 / 120) / np.cos(phi1)
    return np.degrees(lat), np.degrees(lng)


def haversine_m(lat1, lng1, lat2, lng2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lng2) - np.radians(lng1)
    h = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


COLS = ["name", "category", "sub_category", "district", "address", "lat", "lng", "description",
        "fee", "hours", "closed_days", "homepage", "phone", "source"]


def frame(rows):
    df = pd.DataFrame(rows)
    for c in COLS:
        if c not in df:
            df[c] = ""
    return df[COLS]


# ---------------------------------------------------------------- 지하철역
def load_subway():
    s = read_csv("subway_nodes.csv")
    xy = s["노드 WKT"].str.extract(r"POINT\(([\d.]+) ([\d.]+)\)").astype(float)
    s["lng"], s["lat"] = xy[0], xy[1]
    st = (s.groupby(["지하철역명", "시군구명"], as_index=False)
          .agg(lat=("lat", "mean"), lng=("lng", "mean")).rename(columns={"지하철역명": "station", "시군구명": "district"}))
    return st


# ---------------------------------------------------------------- 소스별 로더
def load_culture():
    d = read_csv("culture_facilities.csv")
    catmap = {"미술관/갤러리": "전시", "공연장": "공연", "박물관/기념관": "박물관", "도서관": "도서관",
              "문화원": "문화시설", "문화예술회관": "공연", "기타": "문화시설"}
    return frame({
        "name": d["문화시설명"].map(clean), "category": d["주제분류"].map(catmap).fillna("문화시설"),
        "sub_category": d["주제분류"].map(clean), "district": d["자치구"].map(clean), "address": d["주소"].map(clean),
        "lat": d["위도"], "lng": d["경도"], "description": d["시설소개"].map(clean), "fee": d["관람료"].map(clean),
        "hours": d["관람시간"].map(clean), "closed_days": d["휴관일"].map(clean), "homepage": d["홈페이지"].map(clean),
        "phone": d["전화번호"].map(clean), "source": "문화시설(서울시)"})


def load_heritage():
    d = read_csv("future_heritage.csv")
    desc = d["설명문"].map(clean)
    return frame({
        "name": d["미래유산명"].map(clean), "category": "문화유산", "sub_category": d["분야"].map(clean) + "/" + d["유형 1"].map(clean),
        "district": d["지역"].map(clean), "address": d["소재지"].map(clean), "lat": d["y 좌표"], "lng": d["x 좌표"],
        "description": desc, "source": "서울미래유산"})


def load_parks():
    d = pd.read_excel(RAW / "parks.xlsx", header=2)
    d = d[d["공원명"].notna()]
    desc = (d["공원개요"].map(clean) + " " + d["주요시설"].map(lambda v: f"주요시설: {clean(v)}." if clean(v) else "")).str.strip()
    return frame({
        "name": d["공원명"].map(clean), "category": "공원", "sub_category": "", "district": d["지역"].map(clean),
        "address": d["공원주소"].map(clean), "lat": pd.to_numeric(d["Y좌표(WGS84)"], errors="coerce"),
        "lng": pd.to_numeric(d["X좌표(WGS84)"], errors="coerce"), "description": desc,
        "closed_days": "", "phone": d["전화번호"].map(clean), "source": "서울시 주요 공원현황"})


def load_featured():
    d = read_csv("featured_places.csv")
    return frame({
        "name": d["장소명"].map(clean), "category": d["분류"].map({"공원/광장": "공원", "문화/체육": "볼거리", "공공시설": "볼거리", "가로/마을": "거리"}).fillna("볼거리"),
        "sub_category": d["분류"].map(clean), "address": d["주소"].map(clean), "lat": d["위도"], "lng": d["경도"],
        "description": d["내용"].map(clean), "fee": (d["유무료구분"].map(clean) + " " + d["이용요금"].map(clean)).str.strip(),
        "hours": d["운영시간"].map(clean), "homepage": d["홈페이지 URL"].map(clean), "phone": d["전화번호"].map(clean),
        "source": "서울 대표 장소"})


def load_streets():
    d = read_csv("streets.csv")
    return frame({
        "name": d["최종 표기명"].map(clean), "category": "거리/상권", "sub_category": "", "district": d["행정 구"].map(clean),
        "address": d["지번 주소"].map(clean), "lat": d["중심 좌표 Y"], "lng": d["중심 좌표 X"], "source": "서울 거리/상권"})


def load_markets():
    d = read_csv("markets.csv")
    lat, lng = utmk_to_wgs84(d["X좌표"], d["Y좌표"])
    return frame({
        "name": d["시장명"].map(clean), "category": "시장", "sub_category": d["형태"].map(clean), "district": d["자치구"].map(clean),
        "address": ("서울특별시 " + d["주소"].map(clean)), "lat": lat, "lng": lng, "phone": d["전화번호"].map(clean),
        "source": "서울 전통시장"})


def load_libraries():
    d = read_csv("libraries.csv")
    return frame({
        "name": d["도서관명"].map(clean), "category": "도서관", "sub_category": d["도서관 구분명"].map(clean), "district": d["구명"].map(clean),
        "address": d["주소"].map(clean), "lat": d["위도"], "lng": d["경도"], "hours": d["운영시간"].map(clean),
        "closed_days": d["정기 휴관일"].map(clean), "homepage": d["홈페이지 URL"].map(clean), "phone": d["전화번호"].map(clean),
        "source": "서울 공공도서관"})


# ---------------------------------------------------------------- 박물관 xlsx 로 요금/휴관 보완
def enrich_museums(places):
    m = pd.read_excel(RAW / "museums_info.xlsx")
    m["key"] = m["시설명"].map(norm_name)
    m = m.drop_duplicates("key").set_index("key")
    hit = 0
    for i, row in places[places["category"].isin(["박물관", "전시"])].iterrows():
        k = norm_name(row["name"])
        if k not in m.index:
            continue
        r, filled = m.loc[k], False
        for col, src in [("hours", "평일관람시간"), ("closed_days", "휴관정보")]:
            if not places.at[i, col] and clean(r[src]):
                places.at[i, col], filled = clean(r[src]), True
        fee = " / ".join(f"{lab} {clean(r[c])}" for lab, c in [("어른", "어른관람료"), ("청소년", "청소년관람료"), ("어린이", "어린이관람료")] if clean(r[c]))
        if not places.at[i, "fee"] and fee:
            places.at[i, "fee"], filled = fee, True
        hit += filled
    print(f"박물관 xlsx 로 보완된 장소: {hit}건")
    return places


# ---------------------------------------------------------------- 메인
def main():
    parts = [load_culture(), load_heritage(), load_parks(), load_featured(), load_streets(), load_markets(), load_libraries()]
    df = pd.concat(parts, ignore_index=True)
    print("원본 합계:", len(df))

    df["lat"], df["lng"] = pd.to_numeric(df["lat"], errors="coerce"), pd.to_numeric(df["lng"], errors="coerce")
    # 좌표가 위/경도 뒤바뀐 경우 교정
    swap = df["lat"].between(*SEOUL_LNG) & df["lng"].between(*SEOUL_LAT)
    df.loc[swap, ["lat", "lng"]] = df.loc[swap, ["lng", "lat"]].values
    print("위/경도 뒤바뀜 교정:", int(swap.sum()))

    bad = ~(df["lat"].between(*SEOUL_LAT) & df["lng"].between(*SEOUL_LNG))
    df[bad].to_csv(OUT / "places_dropped_no_coord.csv", index=False, encoding="utf-8-sig")
    print("좌표 없음/서울 밖 제외:", int(bad.sum()))
    df = df[~bad].copy()

    df = df[df["name"] != ""].copy()
    df["category"] = df["category"].replace({"거리": "거리/상권"})
    # 서울 밖(예: 과천 서울대공원) 제외, 자치구 표기 정리("강북구 등" -> "강북구")
    outside = df["district"].str.contains("시$", regex=True) | df["address"].str.contains("과천시|고양시|성남시|구리시|하남시")
    print("서울 밖 제외:", int(outside.sum()), df.loc[outside, "name"].tolist())
    df = df[~outside].copy()
    df["district"] = df["district"].str.extract(r"(\S+구)")[0].fillna(df["address"].str.extract(r"(\S+구)\b")[0]).fillna("")
    # 자치구: 비어 있으면 주소에서 추출
    gu = df["address"].str.extract(r"(\S+구)\b")[0]
    df["district"] = df["district"].where(df["district"] != "", gu).fillna("")

    # 주소·자치구가 모두 없는 항목(책·영화 등 장소가 아닌 미래유산)은 장소 추천에서 제외
    nonplace = (df["address"] == "") & (df["district"] == "")
    df[nonplace].to_csv(OUT / "places_dropped_non_place.csv", index=False, encoding="utf-8-sig")
    print("장소가 아닌 항목 제외:", int(nonplace.sum()))
    df = df[~nonplace].copy()

    # 중복 제거: 같은 이름+구 → 설명이 긴 행 우선
    df["_k"] = df["name"].map(norm_name) + "|" + df["district"]
    df["_len"] = df["description"].str.len()
    before = len(df)
    df = df.sort_values("_len", ascending=False).drop_duplicates("_k").drop(columns=["_k", "_len"])
    print("중복 제거:", before - len(df))

    df = enrich_museums(df.reset_index(drop=True))

    # 가장 가까운 지하철역
    st = load_subway()
    D = haversine_m(df["lat"].values[:, None], df["lng"].values[:, None], st["lat"].values[None, :], st["lng"].values[None, :])
    idx = D.argmin(axis=1)
    df["nearest_subway"] = st["station"].values[idx] + "역"
    df["nearest_subway_m"] = D[np.arange(len(df)), idx].round(0).astype(int)

    df = df.sort_values(["category", "district", "name"]).reset_index(drop=True)
    df.insert(0, "id", [f"P{i:05d}" for i in range(1, len(df) + 1)])
    df["lat"], df["lng"] = df["lat"].round(6), df["lng"].round(6)
    df.to_csv(OUT / "places.csv", index=False, encoding="utf-8-sig")
    st.to_csv(OUT / "subway_stations.csv", index=False, encoding="utf-8-sig")

    # 보조 데이터
    t = read_csv("toilets.csv")
    pd.DataFrame({"name": t["건물명"].map(clean), "address": t["도로명주소"].map(clean), "district": t["구 명칭"].map(clean),
                  "lat": t["y 좌표"], "lng": t["x 좌표"], "hours": t["개방시간"].map(clean)}).to_csv(
        OUT / "amenities_toilets.csv", index=False, encoding="utf-8-sig")
    r = pd.read_excel(RAW / "autumn_routes.xlsx")
    pd.DataFrame({"route_type": r["단풍길종류"], "district": r["자치구(사업소)"], "name": r["노선명(구간)"], "tree": r["수종"],
                  "length_km": r["연장(km)"], "description": r["특징(선정사유)"]}).to_csv(
        OUT / "seasonal_autumn_routes.csv", index=False, encoding="utf-8-sig")

    print("\n=== 최종 places:", len(df), "건 ===")
    print(df["category"].value_counts().to_string())
    print("\n소개글 20자 이상:", int((df["description"].str.len() >= 20).sum()), "건")
    print("자치구 수:", df["district"].nunique())
    print("가까운 역 거리 중앙값(m):", int(df["nearest_subway_m"].median()), " 2km 초과:", int((df["nearest_subway_m"] > 2000).sum()))


if __name__ == "__main__":
    main()
