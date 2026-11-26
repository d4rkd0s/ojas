# SPDX-License-Identifier: CC0-1.0
"""Exact and near-duplicate detection (MinHash LSH over word 5-shingles, Jaccard >= 0.8), the same
rule as v1's build.py but vectorised with numpy so it runs in seconds on a laptop CPU."""

from __future__ import annotations

import re
import zlib
from collections import defaultdict

import numpy as np

P = (1 << 31) - 1
NPERM, BANDS = 64, 16
_rs = np.random.RandomState(1101)
A = _rs.randint(1, P, size=NPERM, dtype=np.int64)
B = _rs.randint(0, P, size=NPERM, dtype=np.int64)


def norm(s: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", s.lower()).split())


def shingles(s: str, k: int = 5) -> np.ndarray:
    w = norm(s).split()
    sh = {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}
    return np.fromiter((zlib.crc32(x.encode()) % P for x in sh), dtype=np.int64, count=len(sh))


def minhash(h: np.ndarray) -> np.ndarray:
    return ((h[:, None] * A[None, :] + B[None, :]) % P).min(axis=0)


class NearDupIndex:
    def __init__(self, thr: float = 0.8):
        self.thr = thr
        self.rows = NPERM // BANDS
        self.buckets: dict[tuple, list[int]] = defaultdict(list)
        self.sets: list[set] = []
        self.keys: list[str] = []

    def _bands(self, mh: np.ndarray):
        return [(b, mh[b * self.rows:(b + 1) * self.rows].tobytes()) for b in range(BANDS)]

    def match(self, text: str, _cache=None) -> str | None:
        h = shingles(text) if _cache is None else _cache[0]
        mh = minhash(h) if _cache is None else _cache[1]
        s = set(h.tolist())
        cands = {i for k in self._bands(mh) for i in self.buckets.get(k, ())}
        for i in cands:
            o = self.sets[i]
            if len(s & o) / max(1, len(s | o)) >= self.thr:
                return self.keys[i]
        return None

    def add(self, text: str, key: str, _cache=None) -> None:
        h = shingles(text) if _cache is None else _cache[0]
        mh = minhash(h) if _cache is None else _cache[1]
        i = len(self.sets)
        self.sets.append(set(h.tolist()))
        self.keys.append(key)
        for k in self._bands(mh):
            self.buckets[k].append(i)


def prepare(text: str):
    h = shingles(text)
    return h, minhash(h)
