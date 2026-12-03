"""길찾기 질문 평가 -> tests/route_eval.md, tests/route_eval.json

실행 (프로젝트 루트):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/route_eval.py

질문마다 기대하는 해석(출발·도착의 종류와 이름)과 결과 종류(경로 / 가까운 역 안내 / 데이터 밖 / 서울 밖 / 못 찾음)를
적어 두고, 서버 코드(app.main.route_answer)를 직접 불러 맞는지 본다.
대표 질문의 경로가 실제 노선도에 비춰 타당한지는 사람이 본 판단을 HUMAN 에 적는다.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import main  # noqa: E402

OUT_MD = ROOT / "tests/route_eval.md"
OUT_JSON = ROOT / "tests/route_eval.json"

# (유형, 질문, 기대 출발 이름 또는 None, 기대 도착 이름, 기대 결과)
# 결과: route(경로 계산) / nearby(출발지 없음 → 가까운 역 안내) / unknown_line(데이터 밖 노선 역) / outside(서울 밖) / not_found
CASES = [
    ("역→장소", "중화역에서 숭례문 가려면 어떻게 가?", "중화역", "숭례문", "route"),
    ("역→장소", "혜화역에서 국립중앙박물관 가는 법", "혜화역", "국립중앙박물관", "route"),
    ("역→장소", "잠실역에서 서울숲 어떻게 가", "잠실역", "서울숲", "route"),
    ("역→역", "강남역에서 홍대입구역까지 어떻게 가", "강남역", "홍대입구역", "route"),
    ("역→역", "사당역에서 이수역 가는 길", "사당역", "이수역", "route"),
    ("역→역", "김포공항역에서 여의도역 가려면", "김포공항역", "여의도역", "route"),
    ("장소→장소", "N서울타워에서 서울숲 가는 길", "N서울타워", "서울숲", "route"),
    ("장소→장소", "경복궁에서 남산골한옥마을 가는 방법", "경복궁", "남산골한옥마을", "route"),
    ("출발지 없음", "숭례문 가는 법", None, "숭례문", "nearby"),
    ("출발지 없음", "북촌한옥마을 가려면", None, "북촌", "nearby"),
    ("띄어쓰기 없음", "중화역에서숭례문가는법", "중화역", "숭례문", "route"),
    ("띄어쓰기 없음", "왕십리역에서광화문역까지어떻게가", "왕십리역", "광화문역", "route"),
    ("없는 장소", "중화역에서 아무개궁전 가는 법", "중화역", None, "not_found"),
    ("서울 밖", "중화역에서 해운대 가는 법", "중화역", None, "outside"),
    ("데이터 밖 노선", "신논현역에서 숭례문 가는 법", "신논현역", "숭례문", "unknown_line"),
    ("데이터 밖 노선", "중화역에서 마곡나루역 가려면", "중화역", "마곡나루역", "unknown_line"),
]

# 사람이 실제 노선도와 비교한 판단 (대표 경로)
HUMAN = {
    "중화역에서 숭례문 가려면 어떻게 가?": "타당(우회). 7호선→태릉입구 6호선→동묘앞 1호선→시청(도보). 실제 앱은 7호선→건대입구 2호선→시청 같은 1회 환승 경로도 비슷한 시간으로 제시. 환승 2회라 승객 체감은 떨어질 수 있음",
    "강남역에서 홍대입구역까지 어떻게 가": "타당. 2호선 직행(강남→홍대입구 17개 역, 실제로도 2호선 한 번에 감)",
    "김포공항역에서 여의도역 가려면": "부분 타당. 5호선 직행은 맞음. 실제로는 9호선 급행이 더 빠르지만 9호선은 데이터에 없음",
    "혜화역에서 국립중앙박물관 가는 법": "타당. 4호선 혜화→이촌 직행이 실제 일반적인 경로(이촌역에서 박물관까지 도보)",
    "사당역에서 이수역 가는 길": "타당. 4호선 한 정거장. 데이터에서는 4호선 역명이 '총신대입구'로 적혀 같은 역으로 묶음",
    "경복궁에서 남산골한옥마을 가는 방법": "타당. 3호선 경복궁역→충무로역 직행(충무로역 근처가 남산골한옥마을)",
    "N서울타워에서 서울숲 가는 길": "부분 타당. 명동 4호선→동대문역사문화공원 2호선→뚝섬(도보) 은 가능한 경로. 서울숲역(수인분당선)이 더 가깝지만 데이터에 없음. N서울타워→명동역 도보(약 1.3km, 남산 오르막)는 시간에 넣지 않음",
}


def judge(case, d):
    kind, q, exp_o, exp_d, exp_res = case
    flt = d["filters"][0]["value"] if d.get("filters") else ""
    o_lab, _, d_lab = flt.partition(" → ")
    ok_o = exp_o is None or exp_o.removesuffix("역") in o_lab
    ok_d = exp_d is None or exp_d.removesuffix("역") in d_lab or any(exp_d in p["name"] for p in d["places"])
    a = d["answer"]
    if d.get("route"):
        got = "route"
    elif "가까운 역은" in a:
        got = "nearby"
    elif "없는 노선" in a:
        got = "unknown_line"
    elif "서울 안의 장소만" in a or "서울 밖" in a:
        got = "outside"
    elif "찾지 못했어요" in a:
        got = "not_found"
    else:
        got = "other"
    return ok_o, ok_d, got


def main_():
    rows = []
    for c in CASES:
        t = time.perf_counter()
        d = main.route_answer(c[1])
        ms = (time.perf_counter() - t) * 1000
        if d is None:
            rows.append({"type": c[0], "question": c[1], "intent": False, "ok_origin": False, "ok_dest": False,
                         "expected": c[4], "got": "의도 인식 실패", "ok": False, "answer": "", "ms": ms})
            continue
        ok_o, ok_d, got = judge(c, d)
        rt = d.get("route") or {}
        rows.append({"type": c[0], "question": c[1], "intent": True, "ok_origin": ok_o, "ok_dest": ok_d,
                     "expected": c[4], "got": got, "ok": ok_o and ok_d and got == c[4], "answer": d["answer"],
                     "legs": [f"{l['line_name']} {l['board']}→{l['alight']}({l['stops']})" for l in rt.get("legs", [])],
                     "total_min": rt.get("total_min"), "links": list(d.get("links", {})), "ms": ms})
        print(c[1], "->", got, "OK" if rows[-1]["ok"] else "XX")
    OUT_JSON.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    n = len(rows)
    L = ["# 길찾기 질문 평가", "",
         f"- 질문 {n}개 (역→장소, 역→역, 장소→장소, 출발지 없음, 띄어쓰기 없음, 없는 장소, 서울 밖, 데이터 밖 노선)",
         f"- 길찾기 의도 인식: **{sum(r['intent'] for r in rows)}/{n}**",
         f"- 출발지 해석: **{sum(r['ok_origin'] for r in rows)}/{n}**, 도착지 해석: **{sum(r['ok_dest'] for r in rows)}/{n}**",
         f"- 결과 종류(경로 / 가까운 역 안내 / 데이터 밖 / 서울 밖 / 못 찾음)까지 모두 맞음: **{sum(r['ok'] for r in rows)}/{n}**",
         f"- 처리 시간(경로 계산 포함, LLM 제외) 중앙값 {sorted(r['ms'] for r in rows)[n // 2]:.0f}ms",
         "- 노선 데이터: 서울교통공사 1~8호선 (역간 소요시간 + 정차 30초 + 환승 4분). 시간은 추정값.", "",
         "| 유형 | 질문 | 기대 | 결과 | 맞음 | 경로 | 총 분 |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['type']} | {r['question']} | {r['expected']} | {r['got']} | {'O' if r['ok'] else 'X'} | "
                 f"{' → '.join(r.get('legs', [])) or '-'} | {r.get('total_min') or '-'} |")
    L += ["", "## 대표 경로를 실제 노선도와 비교 (사람 판단)", ""]
    L += [f"- ‘{q}’: {v}" for q, v in HUMAN.items()]
    L += ["", "## 답변 원문", ""] + [f"- {r['question']} → {r['answer']}" for r in rows]
    L += ["", "## 한계", "",
          "- 서울교통공사 운영 구간만 있다: 1호선은 서울역~청량리, 4호선은 당고개~남태령. 9호선·경의중앙선·수인분당선·신분당선·공항철도·우이신설선 등은 없다.",
          "- 환승 시간은 모든 역에서 4분으로 같다고 본다. 급행, 배차 간격, 막차는 반영하지 않는다.",
          "- 출발지가 장소면 그 장소에서 가장 가까운 1~8호선 역에서 출발한다고 보고, 장소→역 도보 시간은 합계에 넣지 않는다.",
          "- 원본 좌표 오류(2호선 용답역)는 자동으로 빼서, 용답역은 지도에 표시하지 않고 '가까운 역' 후보에서도 빠진다.", ""]
    OUT_MD.write_text("\n".join(L), encoding="utf-8", newline="\n")
    print("저장:", OUT_MD)


if __name__ == "__main__":
    main_()
