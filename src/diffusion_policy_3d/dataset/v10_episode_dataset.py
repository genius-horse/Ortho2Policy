"""One generator and episode-reserved selector supervision, without cross-fitting."""

import copy

import hydra
import numpy as np

from diffusion_policy_3d.common.sampler import SequenceSampler
from diffusion_policy_3d.dataset.base_dataset import BaseDataset


class V10EpisodeDataset(BaseDataset):
    def __init__(self, dataset_spec, split="generator", split_seed=0):
        self.base = hydra.utils.instantiate(dataset_spec)
        eligible = np.flatnonzero(self.base.train_mask)
        if len(eligible) < 6:
            raise ValueError("V10 needs at least six complete demonstration episodes")
        order = np.random.default_rng(split_seed).permutation(eligible)
        reserved = max(1, int(round(len(order) * .1)))
        self.episode_splits = {
            "generator": sorted(map(int, order[2 * reserved:])),
            "selector": sorted(map(int, order[reserved:2 * reserved])),
            "audit": sorted(map(int, order[:reserved])),
        }
        self.replay_buffer = self.base.replay_buffer
        self.horizon, self.pad_before, self.pad_after = (
            self.base.horizon, self.base.pad_before, self.base.pad_after)
        self.set_split(split)

    def set_split(self, split):
        if split not in self.episode_splits:
            raise ValueError("Unknown V10 episode split")
        self.split = split
        self.train_mask = np.zeros(self.replay_buffer.n_episodes, dtype=bool)
        self.train_mask[self.episode_splits[split]] = True
        self.sampler = SequenceSampler(self.replay_buffer, sequence_length=self.horizon,
            pad_before=self.pad_before, pad_after=self.pad_after, episode_mask=self.train_mask)
        self.base = copy.copy(self.base)
        self.base.sampler, self.base.train_mask = self.sampler, self.train_mask

    def subset(self, split):
        result = copy.copy(self)
        result.set_split(split)
        return result

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, index):
        return self.base[index]

    def get_normalizer(self, **kwargs):
        return self.base.get_normalizer(**kwargs)

    def get_validation_dataset(self):
        return self.subset("audit")
