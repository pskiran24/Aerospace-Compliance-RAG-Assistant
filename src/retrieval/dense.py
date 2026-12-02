from functools import lru_cache
import time
import uuid

from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

from src.config import settings


@lru_cache
def embedder():
    cfg = settings()
    return TextEmbedding(
        model_name=cfg.embedding_model,
        threads=1,
    )


@lru_cache
def client():
    cfg = settings()

    return QdrantClient(
        url=cfg.qdrant_url,
        api_key=cfg.qdrant_api_key,
        timeout=180,
    )


def ensure_collection():
    cfg, db = settings(), client()

    if not db.collection_exists(cfg.collection):
        db.create_collection(
            collection_name=cfg.collection,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE,
            ),
        )


def upsert_chunks(chunks):
    if not chunks:
        return 0

    cfg, db = settings(), client()
    ensure_collection()

    vectors = list(
        embedder().embed(
            [c["text"] for c in chunks],
            batch_size=16,
        )
    )

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
            vector=v.tolist(),
            payload=c,
        )
        for c, v in zip(chunks, vectors)
    ]

    batch_size = 25
    total_uploaded = 0

    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]

        for attempt in range(1, 4):
            try:
                db.upsert(
                    collection_name=cfg.collection,
                    points=batch,
                    wait=True,
                )
                total_uploaded += len(batch)
                print(
                    f"Uploaded {total_uploaded}/{len(points)} points"
                )
                break

            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    return total_uploaded


def search_dense(query, limit=12):
    cfg, db = settings(), client()
    ensure_collection()

    vector = next(
        iter(embedder().embed([query]))
    ).tolist()

    hits = db.query_points(
        collection_name=cfg.collection,
        query=vector,
        limit=limit,
        with_payload=True,
    ).points

    return [
        {**h.payload, "dense_score": float(h.score)}
        for h in hits
    ]
