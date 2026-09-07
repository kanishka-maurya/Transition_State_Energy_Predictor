import optuna

from src.tuning.loco.loco_objective import LOCOObjective
from src.utils.logger import Logger

logger = Logger.get_logger()


class LOCOTuner:
    """
    Runs a single Optuna study per model. Each trial is evaluated across
    every LOCO fold (see LOCOObjective), so the resulting best_params
    are already the single hyperparameter set that generalizes best
    across all catalysts -- no separate selection stage is needed.
    """

    def __init__(
        self,
        loco_splits,
        model_names,
        optimization_metric,
        n_trials,
        storage,
        params_store
    ):
        self.loco_splits = loco_splits
        self.model_names = model_names
        self.optimization_metric = optimization_metric
        self.n_trials = n_trials
        self.storage = storage
        self.params_store = params_store

    def _get_direction(self):

        metric = self.optimization_metric.upper()

        if metric in ["MAE", "RMSE"]:
            return "minimize"
        elif metric == "R2":
            return "maximize"

        logger.error(f"Unsupported optimization metric: {metric}")
        raise ValueError(f"Unsupported metric {metric}")

    def run(self):
        """
        Tune every model directly against mean-R2-across-folds.

        Returns
        -------
        dict
            { model_name: {
                "params": best_params,
                "mean_score": float,
                "n_folds": int
              }
            }
        """

        results = {}

        direction = self._get_direction()

        for model_name in self.model_names:

            logger.info(
                f"===== Tuning '{model_name}' across "
                f"{len(self.loco_splits)} LOCO folds ====="
            )

            study_name = f"loco_single_{model_name}"

            objective = LOCOObjective(
                model_name=model_name,
                loco_splits=self.loco_splits,
                optimization_metric=self.optimization_metric
            )

            study = optuna.create_study(
                study_name=study_name,
                direction=direction,
                sampler=optuna.samplers.TPESampler(seed=42),
                storage=self.storage,
                load_if_exists=True
            )

            study.optimize(
                objective,
                n_trials=self.n_trials
            )

            best_params = study.best_params
            best_score = study.best_value

            logger.info(
                f"BEST for '{model_name}' | "
                f"Mean {self.optimization_metric}={best_score:.4f} | "
                f"Params={best_params}"
            )

            path = self.params_store.save(
                strategy="loco_final",
                model_name=model_name,
                params=best_params
            )

            logger.info(
                f"Saved final params for '{model_name}' to {path}"
            )

            results[model_name] = {
                "params": best_params,
                "mean_score": best_score,
                "n_folds": len(self.loco_splits)
            }

        logger.info("Completed single-stage LOCO tuning for all models.")

        return results