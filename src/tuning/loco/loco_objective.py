import numpy as np

from src.models.model_factory import ModelFactory
from src.tuning.search_spaces import SearchSpace
from src.evaluation.metrics import calculate_metrics
from src.utils.logger import Logger

logger = Logger.get_logger()


class LOCOObjective:
    """
    Single-stage LOCO Optuna objective.

    Each trial samples ONE hyperparameter set, then trains and evaluates
    a fresh model on every LOCO fold (each catalyst held out once), and
    returns the mean metric across all folds. This directly optimizes
    for cross-catalyst generalization, rather than tuning per fold and
    selecting afterward.
    """

    def __init__(
        self,
        model_name,
        loco_splits,
        optimization_metric
    ):
        self.model_name = model_name
        self.loco_splits = loco_splits
        self.optimization_metric = optimization_metric

    def __call__(self, trial):

        logger.info(
            f"Starting Trial {trial.number} for model '{self.model_name}'."
        )

        params = SearchSpace.get_search_space(
            trial,
            self.model_name
        )

        logger.info(
            f"Trial {trial.number} sampled parameters: {params}"
        )

        fold_scores = []

        for fold in self.loco_splits:

            catalyst = fold["catalyst"]

            model = ModelFactory.create(
                self.model_name,
                **params
            )

            model.fit(
                fold["X_train"],
                fold["y_train"]
            )

            y_pred = model.predict(
                fold["X_valid"]
            )

            metrics = calculate_metrics(
                fold["y_valid"],
                y_pred
            )

            score = metrics[self.optimization_metric]

            logger.info(
                f"Trial {trial.number} | Model='{self.model_name}' | "
                f"Held-out='{catalyst}' | "
                f"MAE={metrics['MAE']:.4f} | "
                f"RMSE={metrics['RMSE']:.4f} | "
                f"R2={metrics['R2']:.4f}"
            )

            fold_scores.append(score)

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))

        logger.info(
            f"Trial {trial.number} | Model='{self.model_name}' | "
            f"Mean {self.optimization_metric} across "
            f"{len(self.loco_splits)} folds = {mean_score:.6f} "
            f"(std={std_score:.6f})"
        )

        return mean_score