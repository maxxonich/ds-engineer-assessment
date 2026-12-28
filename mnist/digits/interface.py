"""Common interface for all digit classification models."""
from abc import ABC, abstractmethod
from typing import final

import numpy as np

IMAGE_SHAPE = (28, 28, 1)


class ModelNotLoadedError(RuntimeError):
    """The model has no trained parameters, so its answer would be meaningless."""


class DigitClassificationInterface(ABC):
    """Base class for digit models.

    Callers use ``predict``. It is the same for every model: check the image,
    scale it, ask the model, check the answer.

    To write a new model, implement ``_predict``. If the model needs trained
    parameters, also override ``is_loaded``.
    """

    @final
    def predict(self, image: np.ndarray) -> int:
        """Return the digit (0-9) for one image of shape (28, 28, 1).

        The dtype decides the pixel range: uint8 means 0-255, a float type
        means 0-1. Raises ValueError for any other input and
        ModelNotLoadedError if the model has no trained parameters.
        """
        pixels = normalise_image(image)
        if not self.is_loaded:
            raise ModelNotLoadedError(f"{type(self).__name__} has no trained parameters, load a model first")
        digit = int(self._predict(pixels))
        if not 0 <= digit <= 9:
            raise RuntimeError(f"{type(self).__name__} returned {digit}, expected a digit 0-9")
        return digit

    @property
    def is_loaded(self) -> bool:
        """Whether the model can predict. True by default, for models with nothing to load."""
        return True

    @abstractmethod
    def _predict(self, image: np.ndarray) -> int:
        """Return the digit for a checked float32 image of shape (28, 28, 1) in [0, 1].

        The array is a private copy. Reshape it here to whatever the model needs.
        """


def normalise_image(image: np.ndarray) -> np.ndarray:
    """Check the image and return a float32 copy scaled to [0, 1]."""
    image = np.asarray(image)
    if image.shape != IMAGE_SHAPE:
        raise ValueError(f"expected an image of shape {IMAGE_SHAPE}, got {image.shape}")
    if image.dtype == np.uint8:
        return image.astype(np.float32) / 255
    # Guessing the range from the pixel values would misread a nearly black
    # 0-255 image as 0-1, so other integer types are rejected.
    if not np.issubdtype(image.dtype, np.floating):
        raise ValueError(f"expected uint8 pixels (0-255) or float pixels (0-1), got {image.dtype}")
    if not np.isfinite(image).all():
        raise ValueError("image contains NaN or infinity")
    if image.min() < 0 or image.max() > 1:
        raise ValueError(f"float pixels must be in [0, 1], got [{image.min()}, {image.max()}]; use uint8 for 0-255")
    return np.array(image, dtype=np.float32, order="C")
