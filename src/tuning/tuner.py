import optuna
from src.tuning.objective import Objective
from src.utils.logger import Logger

logger = Logger.get_logger()


class OptunaTuner:
    """
    Wrapper around Optuna hyperparameter optimization.

    Performs global model tuning.
    """

    def __init__(
        self,
        model_name,
        X_train,
        y_train,
        X_valid,
        y_valid,
        optimization_metric,
        n_trials,
        name,
        storage
    ):

        self.model_name = model_name
        self.X_train = X_train
        self.y_train = y_train
        self.X_valid = X_valid
        self.y_valid = y_valid
        self.optimization_metric = optimization_metric
        self.n_trials = n_trials
        self.study = None
        self.study_name = name
        self.storage = storage

        logger.info(
            f"Initialized OptunaTuner | "
            f"Model={self.model_name} | "
            f"Metric={self.optimization_metric} | "
            f"Trials={self.n_trials}"
        )

    def _get_direction(self):

        metric = self.optimization_metric.upper()

        if metric in ["MAE", "RMSE"]:

            logger.info(
                f"Optimization direction: minimize ({metric})"
            )

            return "minimize"

        elif metric == "R2":

            logger.info(
                "Optimization direction: maximize (R2)"
            )

            return "maximize"

        else:

            logger.error(
                f"Unsupported optimization metric: {metric}"
            )

            raise ValueError(
                f"Unsupported metric {metric}"
            )

    def optimize(self):
        """
        Run optimization.

        Returns
        -------
        dict
            Best parameters.
        """

        logger.info(
            f"Starting Optuna study '{self.study_name}' "
            f"for model '{self.model_name}'."
        )

        objective = Objective(
            model_name=self.model_name,
            X_train=self.X_train,
            y_train=self.y_train,
            X_valid=self.X_valid,
            y_valid=self.y_valid,
            optimization_metric=self.optimization_metric
        )

        self.study = optuna.create_study(
            study_name=self.study_name,
            direction=self._get_direction(),
            sampler=optuna.samplers.TPESampler(
                seed=42
            ),
            storage=self.storage,
            load_if_exists=True
        )

        logger.info(
            "Optuna study created successfully."
        )

        logger.info(
            f"Running {self.n_trials} optimization trials..."
        )

        self.study.optimize(
            objective,
            n_trials=self.n_trials
        )

        logger.info(
            f"Optimization completed. "
            f"Best score: {self.study.best_value}"
        )

        logger.info(
            f"Best parameters found: "
            f"{self.study.best_params}"
        )

        return self.study.best_params