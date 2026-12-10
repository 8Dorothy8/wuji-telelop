"""Wuji Hand 2 "hold my hand" task: low-dim dataset (imitates pusht_dataset.PushTLowdimDataset).

The zarr (written from live teleop demos) holds, per 30 Hz step:
    data/joint_pos     [T,20]  measured joint angles (rad)
    data/joint_effort  [T,20]  measured joint efforts
    data/effort_delta  [T,20]  effort minus its quiet level (hand open, nothing touching): the touch signal
    data/grip_time     [T,1]   seconds the commanded hand has been closed (0 while open): lets the policy time the hold
    data/action        [T,20]  the joint targets sent to the hand (the demonstrator's command)
    meta/episode_ends          one episode per touch -> grasp -> release

obs = the obs_keys concatenated along the last dim, so obs_dim = sum of their widths.
"""
import copy
from typing import Dict, List

import numpy as np
import torch
import zarr

from diffusion_policy.common.pytorch_util import dict_apply
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.common.sampler import SequenceSampler, downsample_mask, get_val_mask
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from diffusion_policy.model.common.normalizer import LinearNormalizer


class WujiGraspLowdimDataset(BaseLowdimDataset):
    def __init__(self,
            zarr_path,
            obs_keys: List[str] = ('effort_delta', 'grip_time'),
            action_key='action',
            horizon=1,
            pad_before=0,
            pad_after=0,
            seed=42,
            val_ratio=0.0,
            max_train_episodes=None
            ):
        super().__init__()
        self.obs_keys = list(obs_keys)
        self.action_key = action_key
        # in-memory zarr store (this fork's ReplayBuffer expects a zarr root, not the numpy-dict backend)
        self.replay_buffer = ReplayBuffer.copy_from_path(
            zarr_path, store=zarr.MemoryStore(), keys=self.obs_keys + [action_key])

        val_mask = get_val_mask(
            n_episodes=self.replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        train_mask = downsample_mask(
            mask=train_mask,
            max_n=max_train_episodes,
            seed=seed)

        self.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask)
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask)
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        data = self._sample_to_data(self.replay_buffer)
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer[self.action_key][:])

    def __len__(self) -> int:
        return len(self.sampler)

    def _sample_to_data(self, sample):
        obs = np.concatenate([np.asarray(sample[k], dtype=np.float32) for k in self.obs_keys], axis=-1)
        return {
            'obs': obs,                                                   # T, sum of obs widths
            'action': np.asarray(sample[self.action_key], dtype=np.float32),  # T, 20
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.sampler.sample_sequence(idx)
        data = self._sample_to_data(sample)
        return dict_apply(data, torch.from_numpy)
