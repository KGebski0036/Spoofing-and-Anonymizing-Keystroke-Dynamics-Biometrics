from functools import lru_cache
import hashlib
import numpy as np


@lru_cache(maxsize=128)
def orthogonal_matrix(dim: int, salt: str) -> np.ndarray:
    if dim <= 0:
        raise ValueError(f'Embedding dimension must be positive, got {dim}.')
    if not isinstance(salt, str) or not salt:
        raise ValueError('Salt must be a non-empty string.')

    digest = hashlib.sha256(salt.encode('utf-8')).digest()
    seed = np.frombuffer(digest, dtype=np.uint32)
    rng = np.random.default_rng(seed)

    h = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(h)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = (q * signs).astype(np.float64)
    q.setflags(write=False)
    return q


def protect_embedding(vectors: np.ndarray, salt: str | None) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float64)
    if not salt:
        return arr.astype(np.float32)

    if arr.ndim not in (1, 2):
        raise ValueError(f'Expected 1D or 2D embedding array, got shape {arr.shape}.')

    q = orthogonal_matrix(arr.shape[-1], salt)
    protected = arr @ q.T
    norms = np.linalg.norm(protected, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError('Protected embedding cannot be L2-normalized.')
    return (protected / norms).astype(np.float32)