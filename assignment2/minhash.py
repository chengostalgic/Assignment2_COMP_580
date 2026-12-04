"""MinHash signatures and banded LSH for three-word shingle sets."""

from collections.abc import Iterable
from hashlib import shake_256
from struct import Struct

from .datasets.common import content_shingles, shingles

NUM_HASHES = 128
Signature = tuple[int, ...]

_HASH_VALUES = Struct(f"<{NUM_HASHES}Q")
_EMPTY_SIGNATURE = (1 << 64,) * NUM_HASHES


def minhash_signature(shingle_set: Iterable[str]) -> Signature:
    """Take the minimum shingle hash separately for each of 128 functions."""
    minima = list(_EMPTY_SIGNATURE)
    for shingle in shingle_set:
        # Hash function i is the ith 64-bit block of the SHAKE-256 stream.
        digest = shake_256(shingle.encode("utf-8")).digest(_HASH_VALUES.size)
        for index, value in enumerate(_HASH_VALUES.unpack(digest)):
            if value < minima[index]:
                minima[index] = value
    return tuple(minima)


def text_signature(text: str, *, mask_numbers: bool = False) -> Signature:
    """Hash the dataset's three-word shingles, optionally masking numeric tokens."""
    shingle_set = content_shingles(text) if mask_numbers else shingles(text)
    return minhash_signature(shingle_set)


def estimate_jaccard(left: Signature, right: Signature) -> float:
    """Return the fraction of matching coordinates, including 1.0 for two empties."""
    _validate_signature(left)
    _validate_signature(right)
    return sum(a == b for a, b in zip(left, right)) / NUM_HASHES


def _validate_signature(signature: Signature) -> None:
    if len(signature) != NUM_HASHES:
        raise ValueError(f"Expected a signature with {NUM_HASHES} coordinates")


class LSHIndex:
    """Retrieve signatures with at least one matching band using hash buckets.

    Four rows per band gives 32 bands by default. Larger bands reduce the
    chance of retrieving either a similar or a dissimilar pair.
    """

    def __init__(self, rows_per_band: int = 4) -> None:
        if rows_per_band <= 0 or NUM_HASHES % rows_per_band:
            raise ValueError(f"rows_per_band must divide {NUM_HASHES} and be positive")
        self._rows_per_band = rows_per_band
        self._signatures: dict[str, Signature] = {}
        self._buckets: dict[tuple[int, Signature], set[str]] = {}

    def _band_keys(self, signature: Signature) -> Iterable[tuple[int, Signature]]:
        for start in range(0, NUM_HASHES, self._rows_per_band):
            yield start, signature[start : start + self._rows_per_band]

    def add(self, item_id: str, signature: Signature) -> None:
        """Store or replace an item. Empty shingle sets have no indexed bands."""
        _validate_signature(signature)
        previous = self._signatures.pop(item_id, None)
        if previous is not None:
            for band in self._band_keys(previous):
                bucket = self._buckets[band]
                bucket.remove(item_id)
                if not bucket:
                    del self._buckets[band]

        if signature == _EMPTY_SIGNATURE:
            return
        self._signatures[item_id] = signature
        for band in self._band_keys(signature):
            self._buckets.setdefault(band, set()).add(item_id)

    def query(
        self, signature: Signature, *, min_similarity: float = 0.0
    ) -> list[tuple[str, float]]:
        """Rank band matches by estimated similarity, breaking ties by item ID."""
        _validate_signature(signature)
        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between 0 and 1")
        if signature == _EMPTY_SIGNATURE:
            return []

        candidates: set[str] = set()
        for band in self._band_keys(signature):
            candidates.update(self._buckets.get(band, ()))

        matches = []
        for item_id in candidates:
            similarity = estimate_jaccard(signature, self._signatures[item_id])
            if similarity >= min_similarity:
                matches.append((item_id, similarity))
        return sorted(matches, key=lambda match: (-match[1], match[0]))
