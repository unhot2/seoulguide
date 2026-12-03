"""벤치마크용 인덱스 만들기 + 생성 시간·모델 크기 측정.

실행 (프로젝트 루트):
    PYTHONUTF8=1 .venv/Scripts/python.exe tests/bench/build_index.py

- ko-sroberta 벡터 DB: data/vectordb_ko (서비스용 data/vectordb 는 건드리지 않는다)
- e5-small: 서비스 DB 와 같은 방식으로 메모리에서 다시 임베딩해 시간만 잰다
- BM25: kiwipiepy 형태소 토큰으로 인덱스를 만들어 시간만 잰다
결과: tests/bench/index_stats.json
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.places import load_places  # noqa: E402

OUT = ROOT / "tests/bench/index_stats.json"
KO_MODEL = "jhgan/ko-sroberta-multitask"
KO_DB = ROOT / "data/vectordb_ko"


def hf_size(model: str) -> int:
    d = Path.home() / ".cache/huggingface/hub" / ("models--" + model.replace("/", "--"))
    return sum(f.stat().st_size for f in (d / "blobs").glob("*")) if d.exists() else 0


def main():
    places = load_places()
    docs = [p.to_document() for p in places]
    stats = {"documents": len(docs)}

    # BM25
    from bm25_tok import tokenize  # noqa
    from rank_bm25 import BM25Okapi
    t = time.time()
    BM25Okapi([tokenize(d) for d in docs])
    stats["bm25_build_s"] = round(time.time() - t, 2)
    print("bm25", stats["bm25_build_s"])

    # e5-small (서비스와 같은 함수)
    from app.embedding import MODEL_NAME, embed_passages
    embed_passages(docs[:2])  # 모델 로딩은 시간에서 뺀다
    t = time.time()
    embed_passages(docs)
    stats["e5_build_s"] = round(time.time() - t, 2)
    stats["e5_model"] = MODEL_NAME
    stats["e5_size_mb"] = round(hf_size(MODEL_NAME) / 1e6, 1)
    print("e5", stats["e5_build_s"])

    # ko-sroberta -> data/vectordb_ko
    import chromadb
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(KO_MODEL)
    m.encode(docs[:2])
    t = time.time()
    vecs = m.encode(docs, batch_size=64, normalize_embeddings=True, show_progress_bar=True).tolist()
    client = chromadb.PersistentClient(path=str(KO_DB))
    try:
        client.delete_collection("places")
    except Exception:
        pass
    col = client.create_collection("places", metadata={"hnsw:space": "cosine", "embed_model": KO_MODEL})
    for i in range(0, len(places), 500):
        col.add(ids=[p.id for p in places[i:i + 500]], documents=docs[i:i + 500], embeddings=vecs[i:i + 500])
    stats["ko_build_s"] = round(time.time() - t, 2)
    stats["ko_model"] = KO_MODEL
    stats["ko_size_mb"] = round(hf_size(KO_MODEL) / 1e6, 1)
    print("ko", stats["ko_build_s"], col.count())

    OUT.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    main()
