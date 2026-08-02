from src.evaluation.base_evaluator import BaseEvaluator
from src.evaluation.metrics import calculate_metrics


class StratifiedEvaluator(BaseEvaluator):
    """
    Evaluator for one Stratified K-Fold split.

    The experiment layer is responsible for:
    - creating folds
    - maintaining catalyst distribution

    This class only:
    - trains the model
    - predicts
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
        Initialize Stratified evaluator.

        Parameters
        ----------
        X_train : dataframe
            Training features.

        y_train : series
            Training target.

        X_test : dataframe
            Validation features.

        y_test : series
            Validation target.
        """


        self.X_train = X_train

        self.y_train = y_train

        self.X_test = X_test

        self.y_test = y_test



    def evaluate(self, model):
        """
        Evaluate model on one fold.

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