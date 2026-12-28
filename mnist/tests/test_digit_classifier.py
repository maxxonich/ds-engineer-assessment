import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier

from digits import DigitClassificationInterface, DigitClassifier, ModelNotLoadedError, register_algorithm
from digits.cnn_model import CnnDigitClassifier, SmallCNN
from digits.interface import normalise_image
from digits.random_model import RandomDigitClassifier
from digits.rf_model import RandomForestDigitClassifier


class AlwaysSeven(DigitClassificationInterface):
    def _predict(self, image):
        return 7


# Input scaling


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_uint8_and_float_give_identical_pixels(dtype):
    image = (np.arange(28 * 28) % 256).astype(np.uint8).reshape(28, 28, 1)
    pixels = normalise_image(image)
    assert pixels.dtype == np.float32
    assert (pixels.min(), pixels.max()) == (0, 1)
    np.testing.assert_array_equal(pixels, normalise_image(image.astype(dtype) / 255))


def test_uint8_and_float_give_the_same_digit(digit_images, fitted_forest):
    torch.manual_seed(0)
    models = [DigitClassifier("rf", model=fitted_forest), DigitClassifier("cnn", allow_random_weights=True)]
    for image in digit_images[0][-50:]:
        for model in models:
            assert model.predict(image) == model.predict(image / 255)


def test_forest_recognises_uint8_images(digit_images, fitted_forest):
    # Fails if raw 0-255 pixels reach a forest trained on 0-1 pixels.
    images, y = digit_images
    clf = DigitClassifier("rf", model=fitted_forest)
    correct = sum(clf.predict(image) == label for image, label in zip(images[-100:], y[-100:], strict=True))
    assert correct >= 80


# Models without trained parameters


@pytest.mark.parametrize("name, kwargs", [("cnn", {}), ("rf", {}), ("rf", {"model": RandomForestClassifier()})])
def test_untrained_model_refuses_to_predict(name, kwargs):
    clf = DigitClassifier(name, **kwargs)
    with pytest.raises(ModelNotLoadedError):
        clf.predict(np.zeros((28, 28, 1)))


def test_cnn_loads_saved_weights(tmp_path, digit_images):
    net = SmallCNN()
    path = tmp_path / "w.pt"
    torch.save(net.state_dict(), path)
    loaded = CnnDigitClassifier(weights_path=str(path))
    for name, weights in net.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[name], weights)
    image = digit_images[0][0]
    assert loaded.predict(image) == DigitClassifier("cnn", model=net).predict(image)


def test_rf_loads_saved_model(tmp_path, digit_images, fitted_forest):
    path = tmp_path / "rf.joblib"
    joblib.dump(fitted_forest, path)
    image = digit_images[0][0]
    expected = DigitClassifier("rf", model=fitted_forest).predict(image)
    assert DigitClassifier("rf", model_path=str(path)).predict(image) == expected


# What each model gets as input


def test_model_input_formats():
    image = np.arange(28 * 28, dtype=np.float32).reshape(28, 28, 1)
    assert CnnDigitClassifier.to_tensor(image).shape == (1, 1, 28, 28)
    assert RandomForestDigitClassifier.to_vector(image).shape == (784,)
    crop = RandomDigitClassifier.center_crop(image)
    assert crop.shape == (10, 10)
    assert crop[0, 0] == image[9, 9, 0]
    assert crop[-1, -1] == image[18, 18, 0]


def test_rand_repeats_with_the_same_seed():
    image = np.zeros((28, 28, 1))
    a, b = DigitClassifier("rand", seed=4), DigitClassifier("rand", seed=4)
    assert [a.predict(image) for _ in range(20)] == [b.predict(image) for _ in range(20)]


# DigitClassifier and the registry


def test_unknown_algorithm():
    with pytest.raises(ValueError, match="unknown algorithm"):
        DigitClassifier("svm")


def test_train_is_not_implemented():
    with pytest.raises(NotImplementedError):
        DigitClassifier("rand").train()


def test_custom_algorithm_can_be_registered():
    register_algorithm("seven", AlwaysSeven)
    assert DigitClassifier("seven").predict(np.zeros((28, 28, 1))) == 7


@pytest.mark.parametrize("name", ["cnn", "rf", "rand", "seven"])
def test_taken_name_needs_explicit_overwrite(name):
    register_algorithm("seven", AlwaysSeven)
    with pytest.raises(ValueError, match="already exists"):
        register_algorithm(name, AlwaysSeven)
    register_algorithm(name, AlwaysSeven, overwrite=True)
    assert isinstance(DigitClassifier(name).model, AlwaysSeven)


def test_object_without_interface_is_rejected():
    register_algorithm("bad", lambda: object())
    with pytest.raises(TypeError):
        DigitClassifier("bad")


def test_model_answer_must_be_a_digit():
    class AlwaysTen(DigitClassificationInterface):
        def _predict(self, image):
            return 10

    with pytest.raises(RuntimeError, match="expected a digit"):
        AlwaysTen().predict(np.zeros((28, 28, 1)))


def test_torch_is_imported_only_for_cnn():
    code = (
        "import sys; from digits import DigitClassifier; "
        "DigitClassifier('rf'); DigitClassifier('rand'); assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)
