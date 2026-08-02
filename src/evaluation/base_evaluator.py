from abc import ABC, abstractmethod


class BaseEvaluator(ABC):
    """
    Abstract base class for evaluation strategies.

    Every evaluator must implement:
    - evaluate()
    """


    @abstractmethod
    def evaluate(self, model):
        """
        Evaluate a model.

        Parameters
        ----------
        model : BaseModel
            Model wrapper object.

        Returns
        -------
        dict
            Evaluation metrics.
        """

        pass