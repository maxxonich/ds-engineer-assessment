"""Convolutional network digit model (PyTorch). Input is a 28x28x1 tensor."""
import numpy as np
import torch
from torch import nn

from .interface import DigitClassificationInterface


class SmallCNN(nn.Module):
    """Two conv blocks and a linear head. Expects (batch, 1, 28, 28)."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 14x14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 7x7
        )
        self.head = nn.Linear(32 * 7 * 7, 10)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


class CnnDigitClassifier(DigitClassificationInterface):
    """Runs a :class:`SmallCNN`, optionally loading trained weights.

    ``weights_path`` is a ``state_dict`` saved with ``torch.save``. ``model``
    is a ready network, taken as trained. With neither, ``predict`` raises
    ModelNotLoadedError unless ``allow_random_weights=True``, which is only
    useful for checking the plumbing.
    """

    def __init__(
        self,
        weights_path: str | None = None,
        model: nn.Module | None = None,
        allow_random_weights: bool = False,
    ):
        self._is_loaded = weights_path is not None or model is not None or allow_random_weights
        self.model = model if model is not None else SmallCNN()
        if weights_path is not None:
            self.model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        self.model.eval()

    @property
    def is_loaded(self) -> bool:
        return self._is_loaded

    @staticmethod
    def to_tensor(image: np.ndarray) -> torch.Tensor:
        """28x28x1 (HWC) image -> (1, 1, 28, 28) tensor."""
        return torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).contiguous()

    def _predict(self, image: np.ndarray) -> int:
        with torch.no_grad():
            return int(self.model(self.to_tensor(image)).argmax(dim=1).item())
