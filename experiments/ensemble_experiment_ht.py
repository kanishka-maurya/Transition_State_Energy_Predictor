from pathlib import Path
import pandas as pd
from cross_validation.loco_cv import LOCOExperiment
from cross_validation.stratified_cv import StratifiedExperiment
from cross_validation.randomized_cv import RandomizedExperiment
from src.tuning.params_store import ParamsStore
from src.utils.logger import Logger

logger = Logger.get_logger()


def get_top_models(
    comparison_df,
    k,
    metric_cols=(
        "LOCO_R2",
        "Stratified_R2",
        "Randomized_R2"
    )
):
    """
    Rank models by mean R2 across the given metric
    columns and return the top-k model names.
    """
    ranked = comparison_df.copy()

    ranked["avg_R2"] = ranked[list(metric_cols)].mean(axis=1)

    ranked = ranked.sort_values(
        "avg_R2",
        ascending=False
    )

    top_models = ranked["Model"].head(k).tolist()

    logger.info(
        f"Top-{k} models by avg R2: {top_models}"
    )

    return top_models


class EnsembleExperiment:
    """
    Builds Voting and Stacking ensembles from the top-k
    performing base models (k = 5, 3, 2) and evaluates
    each ensemble using LOCO, Stratified, and Randomized
    cross-validation.
    """

    def __init__(
        self,
        data,
        target_column,
        catalyst_column,
        comparison_df,
        top_ks=(5, 3, 2),
        ensemble_types=("voting", "stacking"),
        params_dir="results/decorrelated/tuning",
        result_dir="results/ensemble"
    ):

        self.data = data
        self.target_column = target_column
        self.catalyst_column = catalyst_column
        self.comparison_df = comparison_df
        self.top_ks = top_ks
        self.ensemble_types = ensemble_types
        self.store = ParamsStore(base_dir=params_dir)
        self.result_dir = Path(result_dir)

        for sub in ["loco", "stratified", "randomized", "comparison"]:
            (self.result_dir / sub).mkdir(
                parents=True,
                exist_ok=True
            )

    def run(self):

        comparison = []

        for k in self.top_ks:

            top_models = get_top_models(
                self.comparison_df,
                k
            )

            for ensemble_type in self.ensemble_types:

                label = f"{ensemble_type}_top{k}"

                print("=" * 70)
                print(f"Running {label} | models={top_models}")
                print("=" * 70)

                # -------------------------
                # LOCO
                # -------------------------

                loco_best_params = {
                    "base_models": top_models,
                    "ensemble_type": ensemble_type,
                    "base_params": self.store.load_all(
                        "loco", top_models
                    )
                }

                loco = LOCOExperiment(
                    data=self.data,
                    catalyst_column=self.catalyst_column,
                    target_column=self.target_column,
                    model_name="ensemble",
                    best_params=loco_best_params
                )

                loco_result = loco.run()

                loco_result["results"].to_csv(
                    self.result_dir / "loco" / f"{label}.csv",
                    index=False
                )

                # -------------------------
                # Stratified
                # -------------------------

                stratified_best_params = {
                    "base_models": top_models,
                    "ensemble_type": ensemble_type,
                    "base_params": self.store.load_all(
                        "stratified", top_models
                    )
                }

                stratified = StratifiedExperiment(
                    data=self.data,
                    stratify_column=self.catalyst_column,
                    target_column=self.target_column,
                    model_name="ensemble",
                    best_params=stratified_best_params,
                    n_splits=5
                )

                stratified_result = stratified.run()

                stratified_result["results"].to_csv(
                    self.result_dir / "stratified" / f"{label}.csv",
                    index=False
                )

                # -------------------------
                # Randomized
                # -------------------------

                randomized_best_params = {
                    "base_models": top_models,
                    "ensemble_type": ensemble_type,
                    "base_params": self.store.load_all(
                        "randomized", top_models
                    )
                }

                randomized = RandomizedExperiment(
                    data=self.data,
                    target_column=self.target_column,
                    exclude_column=self.catalyst_column,
                    model_name="ensemble",
                    best_params=randomized_best_params,
                    n_splits=5
                )

                randomized_result = randomized.run()

                randomized_result["results"].to_csv(
                    self.result_dir / "randomized" / f"{label}.csv",
                    index=False
                )

                comparison.append({
                    "Ensemble": label,
                    "Base_Models": top_models,

                    "LOCO_MAE": loco_result["summary"]["mean_MAE"],
                    "LOCO_RMSE": loco_result["summary"]["mean_RMSE"],
                    "LOCO_R2": loco_result["summary"]["mean_R2"],

                    "Stratified_MAE": stratified_result["summary"]["mean_MAE"],
                    "Stratified_RMSE": stratified_result["summary"]["mean_RMSE"],
                    "Stratified_R2": stratified_result["summary"]["mean_R2"],

                    "Randomized_MAE": randomized_result["summary"]["mean_MAE"],
                    "Randomized_RMSE": randomized_result["summary"]["mean_RMSE"],
                    "Randomized_R2": randomized_result["summary"]["mean_R2"],
                })

        comparison_df = pd.DataFrame(comparison)

        comparison_df.to_csv(
            self.result_dir / "comparison" / "ensemble_comparison.csv",
            index=False
        )

        logger.info("Ensemble experiments completed.")

        return comparison_df