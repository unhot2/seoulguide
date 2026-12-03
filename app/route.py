"""지하철 길찾기 (서울교통공사 1~8호선).

데이터 (data/raw/subway/, 서울 열린데이터광장·공공데이터포털, 공공누리)
- seoul_metro_station_distance_240810.csv : 서울교통공사 역간거리 및 소요시간 (호선, 역명, 소요시간, 역간거리) — 역 순서·간선 가중치
- seoul_metro_station_coords_20250814.csv : 서울교통공사 1~8호선 역사 좌표(위경도) — 지도 표시·장소에서 가까운 역 찾기

그래프: 노드 = (호선, 역), 간선 = 같은 호선 인접역(파일의 소요시간 + 정차 30초), 환승 = 같은 역 이름의 다른 호선(4분).
서울교통공사 운영 구간만 있다: 1호선은 서울역~청량리, 4호선은 당고개~남태령, 9호선·경의중앙선·신분당선·공항철도 등은 없다.
"""
import csv
import heapq
import io
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/subway"
DIST_CSV = RAW / "seoul_metro_station_distance_240810.csv"
COORD_CSV = RAW / "seoul_metro_station_coords_20250814.csv"

DWELL_S = 30          # 역마다 정차 시간
TRANSFER_S = 240      # 환승 4분
WALK_M_PER_MIN = 67   # 도보 속도 (약 4km/h)
LINE_COLORS = {"1": "#0052A4", "2": "#00A84D", "3": "#EF7C1C", "4": "#00A5DE",
               "5": "#996CAC", "6": "#CD7C2F", "7": "#747F00", "8": "#E6186C"}
# 파일은 호선마다 한 줄로 이어져 있어, 지선의 첫 역은 바로 앞 행이 아니라 아래 역에 붙는다
BRANCH_FROM = {("2", "용답"): "성수", ("2", "도림천"): "신도림", ("5", "둔촌동"): "강동"}
# 두 파일에서 이름이 다른 같은 역: 7호선 '이수' = 4호선 '총신대입구'(환승역), '자양' = 좌표 파일의 '뚝섬유원지'(역명 변경)
SAME_STATION = [("이수", "총신대입구")]
COORD_ALIAS = {"자양": "뚝섬유원지", "이수": "총신대입구"}
MAX_NEIGHBOR_M = 5000  # 좌표가 이웃 역들과 모두 이만큼 넘게 떨어지면 원본 좌표 오류로 보고 버린다


def norm_station(name: str) -> str:
    """'회현(남대문시장)역' -> '회현', '서울역역' -> '서울', '신내역' -> '신내'"""
    n = re.sub(r"\(.*?\)", "", name or "").strip()
    while n.endswith("역") and len(n) > 2:
        n = n[:-1]
    return n


def _read(path: Path) -> list[dict]:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return list(csv.DictReader(io.StringIO(raw.decode(enc))))
        except UnicodeDecodeError:
            continue
    raise ValueError(path)


def _secs(t: str) -> int:
    m, s = (t or "0:0").split(":")
    return int(m) * 60 + int(s)


def haversine(lat1, lng1, lat2, lng2) -> float:
    r = 6371000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class SubwayGraph:
    def __init__(self):
        self.adj: dict[tuple, list[tuple]] = {}
        self.lines_of: dict[str, set] = {}
        rows = _read(DIST_CSV)
        prev = None
        for r in rows:
            line, st = r["호선"].strip(), norm_station(r["역명"])
            node = (line, st)
            self.adj.setdefault(node, [])
            self.lines_of.setdefault(st, set()).add(line)
            frm = BRANCH_FROM.get((line, st))
            if frm:
                a = (line, frm)
            elif prev and prev[0] == line and _secs(r["소요시간"]) > 0:
                a = prev
            else:
                a = None
            if a and a != node:
                w = _secs(r["소요시간"]) + DWELL_S
                self.adj[a].append((node, w))
                self.adj[node].append((a, w))
            prev = node
        for a, b in SAME_STATION:
            for la in self.lines_of.get(a, ()):
                for lb in self.lines_of.get(b, ()):
                    self.adj[(la, a)].append(((lb, b), TRANSFER_S))
                    self.adj[(lb, b)].append(((la, a), TRANSFER_S))
        for st, lines in self.lines_of.items():
            for l1 in lines:
                for l2 in lines:
                    if l1 != l2:
                        self.adj[(l1, st)].append(((l2, st), TRANSFER_S))
        self.coords: dict[str, tuple[float, float]] = {}
        acc: dict[str, list] = {}
        for r in _read(COORD_CSV):
            try:
                acc.setdefault(norm_station(r["역명"]), []).append((float(r["위도"]), float(r["경도"])))
            except (TypeError, ValueError):
                continue
        for st, pts in acc.items():
            self.coords[st] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        for st, alias in COORD_ALIAS.items():
            if st not in self.coords and alias in self.coords:
                self.coords[st] = self.coords[alias]
        # 원본 좌표 검사: 이웃 역(같은 호선 앞뒤) 모두와 5km 넘게 떨어진 좌표는 잘못 적힌 것으로 보고 뺀다 (예: 2호선 용답)
        self.bad_coords = []
        for st in list(self.coords):
            nbrs = {v[1] for l in self.lines_of.get(st, ()) for v, w in self.adj[(l, st)] if v[1] != st and v[1] in self.coords}
            if nbrs and all(haversine(*self.coords[st], *self.coords[n]) > MAX_NEIGHBOR_M for n in nbrs):
                self.bad_coords.append(st)
        for st in self.bad_coords:
            del self.coords[st]

    def has(self, st: str) -> bool:
        return norm_station(st) in self.lines_of

    def nearest(self, lat: float, lng: float, n: int = 3, max_m: float = 2000) -> list[tuple[str, float]]:
        """좌표에서 가까운 그래프 역 n개 (직선거리 m)."""
        d = sorted(((st, haversine(lat, lng, *c)) for st, c in self.coords.items() if st in self.lines_of), key=lambda x: x[1])
        return [x for x in d[:n] if x[1] <= max_m]

    def shortest(self, src: str, dst_options: list[tuple[str, float]]):
        """src 역에서 dst 후보(역, 내린 뒤 도보 m) 중 '탑승 + 도보' 가 가장 짧은 경로."""
        src = norm_station(src)
        if src not in self.lines_of:
            return None
        dist, prev = {}, {}
        pq = []
        for l in self.lines_of[src]:
            dist[(l, src)] = 0
            heapq.heappush(pq, (0, (l, src)))
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, 1e18):
                continue
            for v, w in self.adj[u]:
                nd = d + w
                if nd < dist.get(v, 1e18):
                    dist[v], prev[v] = nd, u
                    heapq.heappush(pq, (nd, v))
        best = None
        for st, walk_m in dst_options:
            st = norm_station(st)
            for l in self.lines_of.get(st, ()):
                node = (l, st)
                if node in dist:
                    total = dist[node] + walk_m / WALK_M_PER_MIN * 60
                    if best is None or total < best[0]:
                        best = (total, node, walk_m)
        if not best:
            return None
        path = [best[1]]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        path.reverse()
        return path, dist[best[1]], best[2]


@dataclass
class Leg:
    line: str
    board: str
    alight: str
    stops: int
    color: str


@dataclass
class Route:
    origin_label: str
    dest_label: str
    origin_station: str
    dest_station: str
    legs: list[Leg] = field(default_factory=list)
    ride_min: int = 0
    walk_m: int = 0
    walk_min: int = 0
    total_min: int = 0
    transfers: int = 0
    stations: list[dict] = field(default_factory=list)   # 지도용: 출발·환승·도착 역 좌표
    path: list[dict] = field(default_factory=list)       # 지도용: 지나는 모든 역 (호선, 역, 좌표)
    alternatives: list[dict] = field(default_factory=list)  # 다른 하차역 후보의 총 소요(비교용)

    def to_dict(self):
        return {"origin": self.origin_label, "dest": self.dest_label, "origin_station": self.origin_station + "역",
                "dest_station": self.dest_station + "역",
                "legs": [{"line": l.line, "line_name": f"{l.line}호선", "board": l.board + "역", "alight": l.alight + "역",
                          "stops": l.stops, "color": l.color} for l in self.legs],
                "ride_min": self.ride_min, "transfers": self.transfers, "walk_m": self.walk_m, "walk_min": self.walk_min,
                "total_min": self.total_min, "stations": self.stations, "path": self.path,
                "alternatives": self.alternatives}


def route_station_eq(a: str, b: str) -> bool:
    return norm_station(a) == norm_station(b)


def build_route(g: SubwayGraph, origin_station: str, dest_options: list[tuple[str, float]],
                origin_label: str, dest_label: str) -> Route | None:
    res = g.shortest(origin_station, dest_options)
    if not res:
        return None
    path, secs, walk_m = res
    legs: list[Leg] = []
    for node in path:
        line, st = node
        if legs and legs[-1].line == line:
            legs[-1].alight = st
            legs[-1].stops += 1
        elif legs and legs[-1].alight == st:   # 환승 노드: 같은 역, 다른 호선
            legs.append(Leg(line, st, st, 0, LINE_COLORS.get(line, "#888")))
        else:
            legs.append(Leg(line, st, st, 0, LINE_COLORS.get(line, "#888")))
    legs = [l for l in legs if l.stops > 0]
    r = Route(origin_label, dest_label, norm_station(origin_station), path[-1][1], legs)
    r.ride_min = max(1, round(secs / 60))
    r.transfers = max(0, len(legs) - 1)
    r.walk_m = int(round(walk_m))
    r.walk_min = max(1, round(walk_m / WALK_M_PER_MIN)) if walk_m else 0
    r.total_min = r.ride_min + r.walk_min
    seen = []
    for kind, st in [("출발", r.origin_station)] + [("환승", l.board) for l in legs[1:]] + [("도착", r.dest_station)]:
        if st in g.coords and st not in [s["name"] for s in seen]:
            lat, lng = g.coords[st]
            seen.append({"name": st, "label": st + "역", "kind": kind, "lat": lat, "lng": lng})
    r.stations = seen
    # 다른 하차역 후보로 내렸을 때 총 소요 (왜 이 역에서 내리는지 보여 주려고)
    for st, wm in dest_options:
        if route_station_eq(st, r.dest_station):
            continue
        alt = g.shortest(origin_station, [(st, wm)])
        if alt:
            r.alternatives.append({"station": norm_station(st) + "역", "walk_m": int(round(wm)),
                                   "total_min": max(1, round(alt[1] / 60)) + (max(1, round(wm / WALK_M_PER_MIN)) if wm else 0)})
    r.path = [{"line": l, "name": st, "color": LINE_COLORS.get(l, "#888"), "lat": g.coords[st][0], "lng": g.coords[st][1]}
              for l, st in path if st in g.coords]
    return r


# ---------------- 질문에서 출발·도착 뽑기 ----------------
_TAIL = r"(?:까지|으로|로|에)?\s*(?:가려면|가는\s*(?:법|길|방법|경로)|어떻게\s*(?:가|갈|가요|가나)|가는지|가고\s*싶|길\s*찾기|경로|가야\s*(?:해|돼|하나|되나))"  # '갈 수 있는 곳' 은 추천 질문이라 넣지 않는다
ROUTE_FULL = re.compile(r"^(?P<o>.+?)\s*(?:에서|부터)\s*(?P<d>.+?)\s*" + _TAIL)
ROUTE_DEST = re.compile(r"^(?P<d>.+?)\s*" + _TAIL)


def parse_route(q: str) -> tuple[str | None, str] | None:
    """'중화역에서 숭례문 가려면 어떻게 가?' -> ('중화역', '숭례문'), '숭례문 가는 법' -> (None, '숭례문')."""
    q = re.sub(r"[?!.~]+", " ", q or "").strip()
    # 출발·도착은 장소·역 이름 정도의 짧은 말이어야 한다. 긴 문장 속 '…에서 …갈 수 있으면' 은 길찾기로 보지 않는다
    short = lambda x: 0 < len(x) <= 20 and len(x.split()) <= 3 and "," not in x
    m = ROUTE_FULL.search(q)
    if m:
        o, d = m.group("o").strip(), m.group("d").strip()
        return (o, d) if short(o) and short(d) else None
    m = ROUTE_DEST.search(q)
    if m:
        d = m.group("d").strip()
        return (None, d) if short(d) else None
    return None


@lru_cache(maxsize=1)
def graph() -> SubwayGraph | None:
    try:
        return SubwayGraph()
    except (OSError, KeyError, ValueError):
        return None
