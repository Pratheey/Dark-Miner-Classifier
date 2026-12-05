"""Sentence embeddings (Phase 4, rung 2).

A pretrained sentence-transformer turns each text into a fixed-length vector
that captures its meaning. The encoder is NOT trained on our labels, so we can
embed every thread once, up front, without leaking anything: only the
classifier on top (logistic regression) is fitted inside each training fold.

Embeddings are cached in results/embeddings/ (git-ignored: derived lab data).
Model downloads go to .hf_cache/ inside the project, on D:, because C: is
nearly full.
"""

import numpy as np

from src.load import PROJECT_ROOT


CACHE = PROJECT_ROOT / "results" / "embeddings"

EMBED_MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",   # 22M params, 256 tokens
    "mpnet": "sentence-transformers/all-mpnet-base-v2",   # 110M params, 384 tokens
    "bge_small": "BAAI/bge-small-en-v1.5",                # 33M params, 512 tokens
}


def _encoder(key):
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(EMBED_MODELS[key], device=device)


def embed_texts(key, texts, cache_name):
    """One vector per text, L2-normalized. Cached by (model, cache_name)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{key}__{cache_name}.npy"
    if path.exists():
        return np.load(path)
    vecs = _encoder(key).encode(list(texts), batch_size=32, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
    np.save(path, vecs)
    return vecs


def embed_post_average(key, threads, max_posts=20):
    """Embed title + first post as one unit and each later non-empty post
    separately (up to max_posts), then average per thread. Replies can then
    add meaning without their length drowning out the first post."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{key}__post_avg{max_posts}.npy"
    if path.exists():
        return np.load(path)
    units, owner = [], []
    for i, (title, posts) in enumerate(zip(threads["title"], threads["posts"])):
        units.append(f"{title}\n{posts[0]}")
        owner.append(i)
        for p in [p for p in posts[1:] if p.strip()][:max_posts - 1]:
            units.append(p)
            owner.append(i)
    vecs = _encoder(key).encode(units, batch_size=64, normalize_embeddings=True,
                                show_progress_bar=False, convert_to_numpy=True)
    owner = np.array(owner)
    out = np.vstack([vecs[owner == i].mean(axis=0) for i in range(len(threads))])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    np.save(path, out)
    return out
