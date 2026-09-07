from pathlib import Path
import pandas as pd
from src.models.model_factory import ModelFactory
from cross_validation.loco_cv import LOCOExperiment
from cross_validation.stratified_cv import StratifiedExperiment
from cross_validation.randomized_cv import RandomizedExperiment
from src.utils.logger import Logger

logger = Logger.get_logger()

class BaselineExperiment:
    """
    Baseline experiment using only catalyst descriptors
    and delta_g_rxn.

    No hyperparameter tuning is performed.
    Default parameters of every model are used.
    """

    def __init__(
        self,
        data,
        feature_columns,
        target_column,
        catalyst_column,
        models,
        result_dir="results/baseline"
    ):

        self.data = data.copy()
        self.feature_columns = feature_columns
        self.target_column = target_column
        self.catalyst_column = catalyst_column
        self.models = models
        self.result_dir = Path(result_dir)

        logger.info(
            "Initializing BaselineExperiment."
        )

        (self.result_dir / "loco").mkdir(
            parents=True,
            exist_ok=True
        )

        (self.result_dir / "stratified").mkdir(
            parents=True,
            exist_ok=True
        )

        (self.result_dir / "randomized").mkdir(
            parents=True,
            exist_ok=True
        )

        (self.result_dir / "comparison").mkdir(
            parents=True,
            exist_ok=True
        )

        logger.info(
            f"Result directory: {self.result_dir}"
        )

    def run(self):

        logger.info(
            "Starting baseline experiment."
        )

        comparison = []

        dataset = self.data[
            self.feature_columns
            + [self.target_column]
            + [self.catalyst_column]
        ].copy()

        logger.info(
            f"Dataset prepared with shape {dataset.shape}"
        )

        for model_name in self.models:

            print("=" * 70)
            print(f"Running {model_name}")
            print("=" * 70)

            logger.info(
                f"Running baseline experiment for model: {model_name}"
            )

            # -------------------------
            # LOCO
            # -------------------------

            logger.info(
                f"Starting LOCO evaluation for {model_name}"
            )

            loco = LOCOExperiment(
                data=dataset,
                catalyst_column=self.catalyst_column,
                target_column=self.target_column,
                model_name=model_name,
                best_params={}
            )

            loco_result = loco.run()

            loco_result["results"].to_csv(
                self.result_dir /
                "loco" /
                f"{model_name}.csv",
                index=False
            )

            logger.info(
                f"LOCO results saved for {model_name}"
            )

            # -------------------------
            # Stratified
            # -------------------------

            logger.info(
                f"Starting Stratified evaluation for {model_name}"
            )

            stratified = StratifiedExperiment(
                data=dataset,
                stratify_column=self.catalyst_column,
                target_column=self.target_column,
                model_name=model_name,
                best_params={},
                n_splits=5
            )

            stratified_result = stratified.run()

            stratified_result["results"].to_csv(
                self.result_dir /
                "stratified" /
                f"{model_name}.csv",
                index=False
            )

            logger.info(
                f"Stratified results saved for {model_name}"
            )

            # -------------------------
            # Randomized
            # -------------------------

            logger.info(
                f"Starting Randomized evaluation for {model_name}"
            )

            randomized = RandomizedExperiment(
                data=dataset,
                target_column=self.target_column,
                exclude_column=self.catalyst_column,
                model_name=model_name,
                best_params={},
                n_splits=5
            )

            randomized_result = randomized.run()

            randomized_result["results"].to_csv(
                self.result_dir /
                "randomized" /
                f"{model_name}.csv",
                index=False
            )

            logger.info(
                f"Randomized results saved for {model_name}"
            )

            comparison.append({

                "Model": model_name,

                "LOCO_MAE":
                    loco_result["summary"]["mean_MAE"],

                "LOCO_RMSE":
                    loco_result["summary"]["mean_RMSE"],

                "LOCO_R2":
                    loco_result["summary"]["mean_R2"],

                "Stratified_MAE":
                    stratified_result["summary"]["mean_MAE"],

                "Stratified_RMSE":
                    stratified_result["summary"]["mean_RMSE"],

                "Stratified_R2":
                    stratified_result["summary"]["mean_R2"],

                "Randomized_MAE":
                    randomized_result["summary"]["mean_MAE"],

                "Randomized_RMSE":
                    randomized_result["summary"]["mean_RMSE"],

                "Randomized_R2":
                    randomized_result["summary"]["mean_R2"]

            })

            logger.info(
                f"Completed baseline experiment for {model_name}"
            )

        comparison_df = pd.DataFrame(comparison)

        comparison_df.to_csv(

            self.result_dir /
            "comparison" /
            "model_comparison.csv",

            index=False

        )

        logger.info(
            "Comparison table saved successfully."
        )

        logger.info(
            "\nFinal Comparison:\n"
            f"{comparison_df}"
        )

        logger.info(
            "Baseline experiment completed successfully."
        )

        return comparison_df