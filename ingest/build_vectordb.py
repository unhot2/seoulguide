"""places.csv -> 로컬 vector DB(Chroma) 적재.

실행 (프로젝트 루트에서):
    python -m ingest.build_vectordb
결과: data/vectordb/ 폴더 (다시 실행하면 컬렉션을 새로 만든다)
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402

from app.embedding import MODEL_NAME, embed_passages  # noqa: E402
from app.places import load_places  # noqa: E402

DB_DIR = ROOT / "data/vectordb"
COLLECTION = "places"


def main():
    places = load_places()
    docs = [p.to_document() for p in places]
    metas = [{
        "name": p.name,
        "category": p.category,
        "district": p.district,
        "is_free": p.is_free,
        "nearest_subway": p.nearest_subway or "",
        "nearest_subway_m": p.nearest_subway_m if p.nearest_subway_m is not None else 99999,
    } for p in places]

    t = time.time()
    print(f"임베딩 모델: {MODEL_NAME}, 문서 {len(docs)}건")
    vecs = embed_passages(docs)
    print(f"임베딩 완료 {time.time() - t:.1f}s")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine", "embed_model": MODEL_NAME})
    B = 500
    for i in range(0, len(places), B):
        col.add(ids=[p.id for p in places[i:i + B]], documents=docs[i:i + B],
                embeddings=vecs[i:i + B], metadatas=metas[i:i + B])
    print(f"적재 완료: {col.count()}건 -> {DB_DIR}")


if __name__ == "__main__":
    main()
