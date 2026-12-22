"""Load SB3 checkpoints with buffered tensor entries (Python 3.12 ZIP workaround)."""

from io import BytesIO
from threading import RLock
from unittest.mock import patch
from zipfile import ZipExtFile

import torch
from stable_baselines3.common import save_util


class _BufferedTorch:
    """Keep torch unchanged; adapt only SB3's temporary module reference."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def load(self, source, *args, **kwargs):
        if isinstance(source, ZipExtFile):
            source = BytesIO(source.read())
        return torch.load(source, *args, **kwargs)


_LOAD_LOCK = RLock()


def load_model(algorithm, path, **kwargs):
    """Load DQN/SAC without passing nested ZIP streams directly to PyTorch.

    Preserves SB3's device handling and weights_only=True tensor loading.
    The saved ZIP format stays unchanged. Use this function for checkpoint
    loads in this project; simultaneous calls through this helper are serialized.
    """
    with _LOAD_LOCK, patch.object(save_util, "th", _BufferedTorch()):
        return algorithm.load(path, **kwargs)
