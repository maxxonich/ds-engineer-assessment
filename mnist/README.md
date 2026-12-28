# Task 3: MNIST classifier (OOP)

`DigitClassifier("cnn" | "rf" | "rand")` takes a 28x28x1 image and returns one int, whatever the algorithm.

```python
import numpy as np
from digits import DigitClassifier

img = np.zeros((28, 28, 1), dtype=np.uint8)
DigitClassifier("rand", seed=0).predict(img)
DigitClassifier("cnn", weights_path="cnn.pt").predict(img)
DigitClassifier("rf", model_path="rf.joblib").predict(img)
```

## Input

The dtype decides the pixel range, and it is the same for all models:

| dtype | range |
|---|---|
| `uint8` | 0-255 |
| any float | 0-1 |

The shape must be exactly (28, 28, 1). Anything else raises `ValueError`: other integer types, NaN or infinity, floats outside 0-1. I don't guess the range from the pixel values, because a nearly black 0-255 image would be taken for a 0-1 image.

The interface scales the image to float32 in [0, 1] once, before the model sees it. A saved CNN or forest must therefore be trained on pixels scaled to [0, 1].

## Layout

- `digits/interface.py`: `DigitClassificationInterface`, the input rules and `ModelNotLoadedError`.
- `digits/cnn_model.py`: `CnnDigitClassifier`, a small PyTorch CNN. Gets a (1, 1, 28, 28) tensor, PyTorch's layout of 28x28x1.
- `digits/rf_model.py`: `RandomForestDigitClassifier`, wraps a fitted scikit-learn forest. Gets a flat vector of 784 pixels.
- `digits/random_model.py`: `RandomDigitClassifier`, returns a random digit. Gets the 10x10 center of the image.
- `digits/classifier.py`: `DigitClassifier`, picks the model by name.
- `tests/test_contract.py`: the same tests run against every model.
- `tests/test_digit_classifier.py`: tests for single models, the registry and `DigitClassifier`.

## Design

`predict` lives in the base class and is not meant to be overridden. It checks and scales the image, calls the model's `_predict`, and checks that the answer is a digit. A model only converts the image to its own format and predicts, so input handling can't differ between models.

Models without trained parameters raise `ModelNotLoadedError` on `predict`. `DigitClassifier("cnn")` and `DigitClassifier("rf")` can still be created without a file. To run the CNN with random weights, for example to test the plumbing, pass `allow_random_weights=True`.

Training isn't implemented, as the task says. `DigitClassifier.train()` raises `NotImplementedError`.

`torch` is imported only when `"cnn"` is chosen, so `rf` and `rand` work without it.

## Adding a model

```python
from digits import DigitClassificationInterface, DigitClassifier, register_algorithm

class AlwaysSeven(DigitClassificationInterface):
    def _predict(self, image):  # float32, (28, 28, 1), values in [0, 1]
        return 7

register_algorithm("seven", AlwaysSeven)
DigitClassifier("seven").predict(img)
```

If the model needs trained parameters, override the `is_loaded` property too. Then add the model to the `model` fixture in `tests/test_contract.py`. Registering a name that is already taken raises `ValueError` unless you pass `overwrite=True`.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
pytest -q
```
