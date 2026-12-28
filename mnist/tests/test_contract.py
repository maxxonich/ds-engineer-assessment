"""Rules every model must follow. Add new models to the ``model`` fixture."""
import numpy as np
import pytest

from digits import DigitClassifier


@pytest.fixture(params=["cnn", "rf", "rand"])
def model(request, fitted_forest):
    kwargs = {
        "cnn": {"allow_random_weights": True},
        "rf": {"model": fitted_forest},
        "rand": {"seed": 1},
    }
    return DigitClassifier(request.param, **kwargs[request.param])


@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32, np.float64])
def test_returns_a_plain_int_digit(model, dtype):
    result = model.predict(np.ones((28, 28, 1), dtype=dtype))
    assert type(result) is int
    assert 0 <= result <= 9


@pytest.mark.parametrize("shape", [(28, 28), (1, 28, 28), (10, 10, 1), (28, 28, 3), (1, 28, 28, 1), (784,)])
def test_wrong_shape_is_rejected(model, shape):
    with pytest.raises(ValueError, match="shape"):
        model.predict(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("dtype", [np.int64, np.int8, bool, complex, object])
def test_ambiguous_dtype_is_rejected(model, dtype):
    with pytest.raises(ValueError, match="uint8"):
        model.predict(np.zeros((28, 28, 1), dtype=dtype))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, -0.1, 1.1, 255.0])
def test_bad_float_pixel_is_rejected(model, value):
    image = np.zeros((28, 28, 1), dtype=np.float32)
    image[0, 0, 0] = value  # a corner, which the random model's crop doesn't cover
    with pytest.raises(ValueError):
        model.predict(image)


def test_accepts_a_flipped_view_and_leaves_it_unchanged(model):
    image = np.random.default_rng(0).random((28, 28, 1))[::-1, ::-1]
    before = image.copy()
    model.predict(image)
    np.testing.assert_array_equal(image, before)
