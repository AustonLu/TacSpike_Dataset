from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def split_sequence_ids(
    sequence_ids: Sequence[str],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 0,
) -> dict[str, str]:
    ids = list(sequence_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    if n == 0:
        return {}

    if n == 1:
        counts = (1, 0, 0)
    elif n == 2:
        counts = (1, 0, 1)
    else:
        n_train = max(1, int(round(n * ratios[0])))
        n_val = max(1, int(round(n * ratios[1])))
        if n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        n_test = n - n_train - n_val
        counts = (n_train, n_val, n_test)

    split_map: dict[str, str] = {}
    offset = 0
    for split, count in zip(("train", "val", "test"), counts):
        for seq_id in ids[offset : offset + count]:
            split_map[seq_id] = split
        offset += count
    return split_map

