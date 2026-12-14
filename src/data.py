"""M2: PyTorch datasets with the swap policy.

TrainSet: each epoch visits every original training clip exactly once. In conditions
pitch, stretch and pitchStretch, with probability swap_prob the clip is replaced by one
of its 4 cached augmented copies. In pitchStretch the kind (pitch or stretch) is picked
first with equal chance, then one of its 4 copies. Two kinds are never stacked.

The swap draws use their own random generator (seeded per run). The batch order comes
from the DataLoader's separate generator. So for the same test fold, core, pitch, stretch
and pitchStretch see the same clips in the same order and start from the same weights;
only the swaps differ.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


class TrainSet(Dataset):
    def __init__(self, orig, labels, variants, mean, std, swap_prob, seed):
        """orig: float16 [N, 64, 173]; variants: list of float16 [N, 4, 64, 173]
        ([] for core); mean, std: float32 [64, 1] from the training originals."""
        self.orig = orig
        self.labels = labels
        self.variants = list(variants)
        self.mean = torch.from_numpy(mean)
        self.std = torch.from_numpy(std)
        self.swap_prob = swap_prob
        self.rng = np.random.default_rng(seed)
        self.n_swapped = 0  # counted for a sanity check, reset each epoch by train.py

    def __len__(self):
        return len(self.orig)

    def __getitem__(self, i):
        x = self.orig[i]
        if self.variants and self.rng.random() < self.swap_prob:
            v = self.variants[self.rng.integers(len(self.variants))]  # pitchStretch: pick the kind,
            x = v[i, self.rng.integers(4)]                              # then 1 of its 4 copies
            self.n_swapped += 1
        return self.as_input(x), int(self.labels[i])

    def as_input(self, x):
        x = (torch.from_numpy(np.asarray(x, dtype=np.float32)) - self.mean) / self.std
        return x.unsqueeze(0)


class MixTrainSet(TrainSet):
    """Same epoch length as the single-clip conditions. Float targets for originals and mixes."""
    def __init__(self, orig, labels, mixtures, targets, mean, std, swap_prob, seed):
        super().__init__(orig, labels, [], mean, std, swap_prob, seed)
        self.mixtures = mixtures
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.original_targets = torch.eye(10, dtype=torch.float32)[labels]

    def __getitem__(self, i):
        if self.rng.random() < self.swap_prob:
            j = self.rng.integers(len(self.mixtures))
            self.n_swapped += 1
            return self.as_input(self.mixtures[j]), self.targets[j]
        return self.as_input(self.orig[i]), self.original_targets[i]


def eval_tensor(orig, mean, std):
    """A whole validation or test fold as one normalised float32 tensor [N, 1, 64, 173].
    Never augmented."""
    x = (np.asarray(orig, dtype=np.float32) - mean) / std
    return torch.from_numpy(x).unsqueeze(1)
