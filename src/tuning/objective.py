from src.models.model_factory import ModelFactory
from src.tuning.search_spaces import SearchSpace
from src.evaluation.metrics import calculate_metrics


class Objective:
    """
    Optuna objective function.

    Responsible for:
    - generating hyperparameters
    - creating model
    - training model
    - evaluating validation performance
    """

    def __init__(
        self,
        model_name,
        X_train,
        y_train,
        X_valid,
        y_valid,
        optimization_metric
    ):

        self.model_name = model_name

        self.X_train = X_train

        self.y_train = y_train

        self.X_valid = X_valid

        self.y_valid = y_valid

        self.optimization_metric = optimization_metric



    def __call__(self, trial):
        """
        Execute one Optuna trial.
        """


        # Generate parameters

        params = SearchSpace.get_search_space(
            trial,
            self.model_name
        )


        # Create fresh model

        model = ModelFactory.create(
            self.model_name,
            **params
        )


        # Train

        model.fit(
            self.X_train,
            self.y_train
        )


        # Predict validation

        y_pred = model.predict(
            self.X_valid
        )


        # Calculate metrics

        metrics = calculate_metrics(
            self.y_valid,
            y_pred
        )


        return metrics[
            self.optimization_metric
        ]