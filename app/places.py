"""places.csv 로딩과 장소 레코드 정리."""
import csv
import html
import re
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLACES_CSV = ROOT / "data/processed/places.csv"
STATIONS_CSV = ROOT / "data/processed/subway_stations.csv"

FREE_WORDS = {"0", "무료", "없음"}


def strip_html(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class Place:
    id: str
    name: str
    category: str
    sub_category: str
    district: str
    address: str
    lat: float
    lng: float
    description: str
    fee: str
    hours: str
    closed_days: str
    homepage: str
    phone: str
    source: str
    nearest_subway: str
    nearest_subway_m: int | None

    @property
    def is_free(self) -> bool:
        f = self.fee.replace(" ", "")
        return f in FREE_WORDS or f.startswith("무료")

    def to_card(self) -> dict:
        """프론트 카드에 보낼 필드. 설명은 HTML 제거 후 짧게."""
        d = asdict(self)
        d["description"] = strip_html(self.description)[:160]
        d["hours"] = strip_html(self.hours)
        d["closed_days"] = "" if self.closed_days in ("정보없음", "") else self.closed_days
        d["is_free"] = self.is_free
        # '○○동 일대' 주소는 동 중심 좌표라 실제 위치·가까운 역이 다를 수 있다
        d["approx_location"] = self.address.endswith("일대")
        d["walk_min"] = max(1, round(self.nearest_subway_m / 67)) if self.nearest_subway_m is not None else None
        return d

    def to_document(self) -> str:
        """vector DB 에 넣을 문서 텍스트. 임베딩 대상."""
        parts = [
            f"{self.name} ({self.category}{'/' + self.sub_category if self.sub_category else ''})",
            f"{self.district} {self.address}",
            f"가까운 역: {self.nearest_subway} {self.nearest_subway_m}m" if self.nearest_subway else "",
            f"요금: {self.fee}" if self.fee else "",
            f"운영시간: {strip_html(self.hours)}" if self.hours else "",
            f"휴관일: {self.closed_days}" if self.closed_days else "",
            strip_html(self.description),
        ]
        return "\n".join(p for p in parts if p)


def _num(s, cast):
    try:
        return cast(s)
    except (TypeError, ValueError):
        return None


def load_places(path: Path = PLACES_CSV) -> list[Place]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        lat, lng = _num(r.get("lat"), float), _num(r.get("lng"), float)
        if lat is None or lng is None:
            continue
        out.append(Place(
            id=r["id"], name=r["name"], category=r["category"], sub_category=r.get("sub_category", ""),
            district=r["district"], address=r.get("address", ""), lat=lat, lng=lng,
            description=r.get("description", ""), fee=r.get("fee", ""), hours=r.get("hours", ""),
            closed_days=r.get("closed_days", ""), homepage=r.get("homepage", ""), phone=r.get("phone", ""),
            source=r.get("source", ""), nearest_subway=r.get("nearest_subway", ""),
            nearest_subway_m=_num(r.get("nearest_subway_m"), lambda v: int(float(v))),
        ))
    return out


def load_stations(path: Path = STATIONS_CSV) -> dict[str, tuple[float, float]]:
    """build_places.py 가 함께 만드는 subway_stations.csv (station, lat, lng). 없으면 빈 dict."""
    if not path.exists():
        return {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            lat, lng = _num(r.get("lat"), float), _num(r.get("lng"), float)
            if lat is not None and lng is not None:
                out[r["station"] + "역"] = (lat, lng)
        return out
