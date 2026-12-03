# 서울시 안내도우미

서울시 공공데이터(places.csv)를 로컬 vector DB(Chroma)에 넣고, 챗봇처럼 물어보면 장소 카드와 지도로 답하는 사이트입니다.

## 폴더 구조

```
seoul-guide/
├─ ingest/
│  ├─ build_places.py     # 공공데이터 원본 -> data/processed/places.csv
│  └─ build_vectordb.py   # places.csv -> data/vectordb (Chroma)
├─ app/
│  ├─ main.py             # FastAPI 서버 (/api/chat, /api/explain, /api/meta, /api/places/{id}) + 화면 서빙
│  ├─ llm.py              # 검색 카드만 근거로 LLM 설명 생성 + 근거 검사 (Ollama 기본, Anthropic 선택)
│  ├─ places.py           # places.csv 로딩, 카드/문서 변환
│  ├─ retriever.py        # 질문에서 조건 뽑기 + 키워드 검색 (vector DB 없을 때 대체)
│  ├─ vector_retriever.py # Chroma 메타데이터 필터 + 의미 검색
│  └─ embedding.py        # 임베딩 모델 (기본 intfloat/multilingual-e5-small)
├─ web/                   # 화면 (index.html, style.css, app.js)
└─ data/
   ├─ raw/                # 공공데이터 원본 (build_places.py 입력)
   ├─ processed/places.csv
   └─ vectordb/           # build_vectordb.py 결과
```

## 실행

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# (원본이 data/raw 에 있으면) 장소 테이블 다시 만들기
python ingest/build_places.py

# vector DB 적재 (첫 실행 때 임베딩 모델 약 470MB 를 내려받음)
python -m ingest.build_vectordb

# 서버 실행
uvicorn app.main:app --reload
```

브라우저에서 http://127.0.0.1:8000 을 엽니다. 사이드바 아래에 "검색: vector DB (...)" 라고 나오면 vector 검색으로 도는 중입니다.

## 검색이 도는 방식

1. 질문에서 조건을 뽑습니다: 자치구(“종로 쪽” → 종로구), 카테고리(박물관, 미술관 → 전시, 시장 …), 무료, 지하철역, “역에서 가까운” → 500m 이내, “비 오는 날” → 실내, “월요일에 여는”.
2. 조건으로 후보를 먼저 거르고, 질문 핵심어(kiwipiepy 형태소 분석)가 데이터에 있으면 그 낱말이 들어간 곳으로 좁힌 뒤, 그 안에서 질문 문장과 의미가 가까운 장소를 찾습니다. 데이터에 없는 주제·서울 밖 지명·글자 없는 입력은 "찾지 못했어요"로 답합니다.
3. 답변 첫 문장은 규칙으로 만듭니다 (`app/main.py` 의 `compose_answer`: 조건, 결과 수, 못 거른 조건 안내).
4. 카드가 먼저 뜨고, 화면이 `/api/explain` 을 따로 불러 LLM 설명을 붙입니다. LLM 은 카드 내용만 근거로 쓰고, 출력은 근거 검사(카드 밖 장소명·카드에 없는 숫자·없는 카드 번호)를 거쳐 걸린 문장을 뺍니다. LLM 이 꺼져 있거나 실패하면 설명 없이 카드만 보입니다.

`data/vectordb` 가 없거나 chromadb 가 설치되지 않았으면 서버는 자동으로 키워드 검색으로 실행됩니다.

## 옵션

- 임베딩 모델 바꾸기: `EMBED_MODEL=jhgan/ko-sroberta-multitask python -m ingest.build_vectordb` (서버도 같은 값으로 실행해야 함)
- 인터넷 없이 파이프라인만 점검: `EMBED_MODEL=hash` (글자 n-gram 해시, 의미 검색 품질은 낮음)
- 지도: Leaflet + OpenStreetMap 타일. 가까운 역 위치 표시는 `data/processed/subway_stations.csv` 가 있을 때만 나옵니다 (build_places.py 가 함께 만듦).

## LLM 설명 설정

기본은 로컬 [Ollama](https://ollama.com) 의 `exaone3.5:7.8b` (LG AI연구원, 한국어 특화, 약 4.8GB) 입니다.

```bash
ollama pull exaone3.5:7.8b     # 한 번만
uvicorn app.main:app           # Ollama 가 켜져 있으면 자동으로 설명이 붙음
```

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` / `anthropic` / `none`(LLM 끄기) |
| `LLM_MODEL` | ollama: `exaone3.5:7.8b`, anthropic: `claude-haiku-5-5` | 다른 모델 (예: `qwen2.5:7b-instruct`) |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama 주소 |
| `LLM_TIMEOUT` | `45` | 초 |

- Anthropic API 를 쓰려면 `pip install anthropic` 후 `ANTHROPIC_API_KEY` 를 설정하고 `LLM_PROVIDER=anthropic` 으로 실행합니다 (키가 없으면 LLM 을 쓰지 않음).
- 측정: `python tests/llm_eval.py` → `tests/llm_eval.md` (근거 검사 통과율, 폴백율, 응답 시간, 검색 없이 LLM 만 쓴 경우와 사실 정확도 비교).

## 지하철 길찾기

"중화역에서 숭례문 가려면 어떻게 가?", "숭례문 가는 법" 처럼 물으면 길찾기로 답합니다 (`app/route.py`).

1. 질문에서 출발·도착을 뽑아 역(1~8호선 역 이름) 또는 장소(places.csv 이름)로 해석합니다. 출발지가 없으면 목적지에서 가까운 역만 안내합니다.
2. 역 그래프(같은 호선 인접역 = 역간 소요시간 + 정차 30초, 같은 역 다른 호선 = 환승 4분)에서 다익스트라로 가장 빠른 경로를 찾습니다. 도착지가 장소면 가까운 역 후보 3곳 중 '열차 + 도보'가 가장 짧은 역에서 내립니다.
3. 화면에 호선 색 배지가 붙은 경로 상자, 카카오맵·네이버지도 길찾기 링크, 지도 위 경로(호선 색 선, 출발·환승·도착 역, 마지막 도보 점선)를 보여 줍니다. LLM 설명은 계산된 경로만 근거로 쓰고, 경로에 없는 호선·역·숫자가 나온 문장은 뺍니다.

노선 데이터 (`data/raw/subway/`, 공공누리 공공저작물)
- 서울 열린데이터광장 [서울교통공사 역간거리 및 소요시간](https://data.seoul.go.kr/dataList/OA-12034/F/1/datasetView.do) (`seoul_metro_station_distance_240810.csv`)
- 공공데이터포털 [서울교통공사 1~8호선 역사 좌표(위경도) 정보](https://www.data.go.kr/data/15099316/fileData.do) (`seoul_metro_station_coords_20250814.csv`)

한계
- 서울교통공사 운영 구간만 있습니다: 1호선은 서울역~청량리, 4호선은 당고개~남태령. 9호선·경의중앙선·수인분당선·신분당선·공항철도 등의 역이 출발·도착이면 "아직 데이터에 없는 노선"이라고 답하고 지도 앱 링크만 줍니다.
- 시간은 추정값입니다 (급행·배차·막차·역별 환승 거리 미반영).
- 원본 좌표 중 2호선 용답역은 시청 근처로 잘못 적혀 있어 자동으로 뺍니다 (이웃 역과 5km 넘게 떨어진 좌표는 버림).
- 측정: `python tests/route_eval.py` → `tests/route_eval.md`
