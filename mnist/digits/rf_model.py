"""Random forest digit model. Works on the flattened 784-pixel vector."""
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from .interface import DigitClassificationInterface


class RandomForestDigitClassifier(DigitClassificationInterface):
    """Wraps a fitted scikit-learn forest.

    Pass either ``model`` (an already fitted estimator) or ``model_path``
    (a joblib file). The forest must be trained on pixels scaled to [0, 1],
    because that is what ``predict`` feeds it. joblib files are pickles, so
    load only files you trust. Without a fitted forest ``predict`` raises
    ModelNotLoadedError.
    """

    def __init__(self, model: RandomForestClassifier | None = None, model_path: str | None = None):
        if model is not None and model_path is not None:
            raise ValueError("pass model or model_path, not both")
        if model_path is not None:
            model = joblib.load(model_path)
        self.model = model if model is not None else RandomForestClassifier()

    @staticmethod
    def to_vector(image: np.ndarray) -> np.ndarray:
        """28x28x1 image -> 1-d array of length 784."""
        return image.reshape(-1)

    @property
    def is_loaded(self) -> bool:
        try:
            check_is_fitted(self.model)
        except NotFittedError:
            return False
        return True

    def _predict(self, image: np.ndarray) -> int:
        return int(self.model.predict(self.to_vector(image)[None, :])[0])
