from functools import lru_cache
import time
import uuid

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.config import settings


@lru_cache
def embedder():
    return SentenceTransformer(settings().embedding_model)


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
                size=embedder().get_sentence_embedding_dimension(),
                distance=models.Distance.COSINE,
            ),
        )


def upsert_chunks(chunks):
    if not chunks:
        return 0

    cfg, db = settings(), client()
    ensure_collection()

    print(f"Generating embeddings for {len(chunks)} chunks...")

    vectors = embedder().encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=16,
    ).tolist()

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
            vector=v,
            payload=c,
        )
        for c, v in zip(chunks, vectors)
    ]

    batch_size = 25
    total_uploaded = 0

    for start in range(0, len(points), batch_size):
        batch = points[start:start + batch_size]
        batch_number = (start // batch_size) + 1
        total_batches = (len(points) + batch_size - 1) // batch_size

        for attempt in range(1, 4):
            try:
                db.upsert(
                    collection_name=cfg.collection,
                    points=batch,
                    wait=True,
                )

                total_uploaded += len(batch)

                print(
                    f"Uploaded batch {batch_number}/{total_batches} "
                    f"({total_uploaded}/{len(points)} points)"
                )
                break

            except Exception as exc:
                if attempt == 3:
                    print(f"Batch {batch_number} failed after 3 attempts.")
                    raise

                wait_seconds = 2 ** attempt

                print(
                    f"Batch {batch_number} attempt {attempt} failed: {exc}"
                )
                print(f"Retrying in {wait_seconds} seconds...")

                time.sleep(wait_seconds)

    print(f"Successfully uploaded {total_uploaded} points to Qdrant.")

    return total_uploaded


def search_dense(query, limit=12):
    cfg, db = settings(), client()
    ensure_collection()

    vector = embedder().encode(
        query,
        normalize_embeddings=True,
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
