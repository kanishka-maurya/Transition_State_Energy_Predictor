from src.evaluation.base_evaluator import BaseEvaluator
from src.evaluation.metrics import calculate_metrics


class LOCOEvaluator(BaseEvaluator):
    """
    Evaluator for a single Leave-One-Catalyst-Out split.

    The experiment layer is responsible for:
    - selecting the catalyst to leave out
    - creating train/test split

    This class only:
    - trains the model
    - generates predictions
    - calculates metrics
    """


    def __init__(
        self,
        X_train,
        y_train,
        X_test,
        y_test
    ):
        """
        Initialize LOCO evaluator.

        Parameters
        ----------
        X_train : dataframe
            Training features.

        y_train : series
            Training target.

        X_test : dataframe
            Test features from unseen catalyst.

        y_test : series
            Test target.
        """


        self.X_train = X_train

        self.y_train = y_train

        self.X_test = X_test

        self.y_test = y_test



    def evaluate(self, model):
        """
        Evaluate model on one LOCO split.

        Parameters
        ----------
        model : BaseModel
            Model wrapper object.

        Returns
        -------
        dict
            Evaluation metrics.
        """


        # Train model

        model.fit(
            self.X_train,
            self.y_train
        )


        # Generate predictions

        y_pred = model.predict(
            self.X_test
        )


        # Calculate metrics

        metrics = calculate_metrics(
            self.y_test,
            y_pred
        )


        return metrics