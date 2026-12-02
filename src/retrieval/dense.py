
from functools import lru_cache
import uuid

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from src.config import settings


@lru_cache
def embedder():
    return SentenceTransformer(settings().embedding_model)


@lru_cache
def client():
    return QdrantClient(url=settings().qdrant_url)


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

    vectors = embedder().encode(
        [c["text"] for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).tolist()

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])),
            vector=v,
            payload=c,
        )
        for c, v in zip(chunks, vectors)
    ]

    db.upsert(collection_name=cfg.collection, points=points)

    return len(points)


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
