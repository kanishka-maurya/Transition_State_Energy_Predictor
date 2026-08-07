from src.models.model_factory import ModelFactory
from src.tuning.search_spaces import SearchSpace
from src.evaluation.metrics import calculate_metrics
from src.utils.logger import Logger

logger = Logger.get_logger()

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

        logger.info(
            f"Starting Trial {trial.number} "
            f"for model '{self.model_name}'."
        )

        # Generate parameters
        params = SearchSpace.get_search_space(
            trial,
            self.model_name
        )

        logger.info(
            f"Trial {trial.number} sampled parameters: {params}"
        )

        # Create fresh model object
        model = ModelFactory.create(
            self.model_name,
            **params
        )

        logger.info(
            f"Training model for Trial {trial.number}."
        )

        # Train
        model.fit(
            self.X_train,
            self.y_train
        )

        logger.info(
            f"Training completed for Trial {trial.number}."
        )

        # Predict validation
        logger.info(
            f"Generating validation predictions for Trial {trial.number}."
        )

        y_pred = model.predict(
            self.X_valid
        )

        # Calculate metrics
        metrics = calculate_metrics(
            self.y_valid,
            y_pred
        )

        logger.info(
            f"Trial {trial.number} results -> "
            f"MAE: {metrics['MAE']:.4f}, "
            f"RMSE: {metrics['RMSE']:.4f}, "
            f"R2: {metrics['R2']:.4f}"
        )

        logger.info(
            f"Optimization metric "
            f"({self.optimization_metric}) = "
            f"{metrics[self.optimization_metric]:.6f}"
        )

        return metrics[
            self.optimization_metric
        ]