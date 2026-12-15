"""Reconstruct sample order independently of worker prefetch and restore rank RNGs."""
import hashlib
import random

import numpy as np
import torch
from torch.utils.data import DistributedSampler


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def capture_rng():
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gauss, cached),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state['python'])
    name, keys, pos, gauss, cached = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


class ClipSampler(DistributedSampler):
    """Yield (clip index, phase seed) for the unfinished part of one epoch."""
    def __init__(self, dataset, world, rank, batch, seed):
        super().__init__(dataset, world, rank, shuffle=True, seed=seed, drop_last=True)
        self.batch = batch
        self.batches = self.num_samples // batch
        if not self.batches:
            raise ValueError('Training split has no complete batch')
        self.resume_at(0)

    def resume_at(self, step):
        epoch, pos = divmod(step, self.batches)
        # Preserve the original epoch permutation keyed by the first global step.
        self.set_epoch(epoch * self.batches)
        self.skip = pos * self.batch

    def __len__(self):
        return self.batches * self.batch - self.skip

    def __iter__(self):
        for offset, index in enumerate(super().__iter__()):
            if self.skip <= offset < self.batches * self.batch:
                yield index, (self.seed, self.epoch, self.rank, offset)
