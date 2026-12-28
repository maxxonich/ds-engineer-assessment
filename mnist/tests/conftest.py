import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier

from digits import classifier


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    monkeypatch.setattr(classifier, "_CUSTOM", {})


@pytest.fixture(scope="session")
def digit_images():
    """uint8 images and labels.

    load_digits ships with scikit-learn (8x8, values 0-16), so the tests don't
    have to download MNIST. The digits are padded to 28x28.
    """
    X, y = load_digits(return_X_y=True)
    images = np.zeros((len(X), 28, 28, 1), dtype=np.uint8)
    images[:, 10:18, 10:18, 0] = (X.reshape(-1, 8, 8) * 255 / 16).astype(np.uint8)
    return images, y


@pytest.fixture(scope="session")
def fitted_forest(digit_images):
    images, y = digit_images
    X = images.reshape(len(images), -1).astype(np.float32) / 255
    return RandomForestClassifier(n_estimators=10, random_state=0).fit(X[:-100], y[:-100])
