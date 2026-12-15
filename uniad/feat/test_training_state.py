"""CPU resume test with a partial epoch and a different worker count."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from training_state import ClipSampler, capture_rng, restore_rng, seed_all


class Samples:
    def __len__(self):
        return 27

    def __getitem__(self, key):
        i, seed = key
        return i, int(np.random.default_rng(seed).integers(6))


def test_rank_resume(tmp_path):
    seed_all(12)
    ds = Samples()
    def batches(rank, step, workers):
        sampler = ClipSampler(ds, 2, rank, 2, 12)
        sampler.resume_at(step)
        loader = DataLoader(ds, batch_size=2, sampler=sampler, num_workers=workers,
                            generator=torch.Generator().manual_seed(12))
        return [(a.tolist(), b.tolist()) for a, b in loader]
    first = batches(0, 0, 0)
    assert batches(0, 2, 1) == first[2:]
    assert batches(0, 6, 0) != first
    assert batches(1, 2, 0) == batches(1, 0, 0)[2:]
    path = tmp_path/'state.pt'
    torch.save(capture_rng(), path)
    def draw():
        return (random.random(), np.random.rand(), torch.rand(1).item())
    expected = draw()
    seed_all(34)
    restore_rng(torch.load(path, weights_only=True))
    assert draw() == expected
