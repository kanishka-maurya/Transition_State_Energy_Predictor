from abc import ABC, abstractmethod
import numpy as np

class BaseModel(ABC):
    """
    Abstract base class for all models.
    Every model in this project must implement these methods.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Generate predictions."""
        pass

    @abstractmethod
    def get_model(self):
        """Return the underlying estimator."""
        pass

    @abstractmethod
    def get_params(self) -> dict:
        """Return model parameters."""
        pass

    @abstractmethod
    def set_params(self, **params):
        """Update model parameters."""
        pass