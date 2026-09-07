from pathlib import Path
import pandas as pd
from src.tuning.params_store import ParamsStore
from cross_validation.loco_cv import LOCOExperiment
from cross_validation.stratified_cv import StratifiedExperiment
from cross_validation.randomized_cv import RandomizedExperiment
from src.utils.logger import Logger

logger = Logger.get_logger()


class TunedEvaluationExperiment:
    """
    Evaluates every model on LOCO, Stratified, and Randomized
    CV using the hyperparameters that were tuned specifically
    for that strategy (i.e. LOCO uses LOCO-tuned params, etc).
    """

    def __init__(
        self,
        data,
        target_column,
        catalyst_column,
        models,
        params_dir="results/decorrelated/tuning",
        result_dir="results/decorrelated_tuned"
    ):
        self.data = data
        self.target_column = target_column
        self.catalyst_column = catalyst_column
        self.models = models
        self.store = ParamsStore(base_dir=params_dir)
        self.result_dir = Path(result_dir)

        for sub in ["loco", "stratified", "randomized", "comparison"]:
            (self.result_dir / sub).mkdir(parents=True, exist_ok=True)

    def run(self):

        comparison = []

        for model_name in self.models:

            print("=" * 70)
            print(f"Evaluating (tuned) {model_name}")
            print("=" * 70)

            loco_params = self.store.load("loco", model_name)
            stratified_params = self.store.load("stratified", model_name)
            randomized_params = self.store.load("randomized", model_name)

            loco = LOCOExperiment(
                data=self.data,
                catalyst_column=self.catalyst_column,
                target_column=self.target_column,
                model_name=model_name,
                best_params=loco_params
            )
            loco_result = loco.run()
            loco_result["results"].to_csv(
                self.result_dir / "loco" / f"{model_name}.csv",
                index=False
            )

            stratified = StratifiedExperiment(
                data=self.data,
                stratify_column=self.catalyst_column,
                target_column=self.target_column,
                model_name=model_name,
                best_params=stratified_params,
                n_splits=5
            )
            stratified_result = stratified.run()
            stratified_result["results"].to_csv(
                self.result_dir / "stratified" / f"{model_name}.csv",
                index=False
            )

            randomized = RandomizedExperiment(
                data=self.data,
                target_column=self.target_column,
                exclude_column=self.catalyst_column,
                model_name=model_name,
                best_params=randomized_params,
                n_splits=5
            )
            randomized_result = randomized.run()
            randomized_result["results"].to_csv(
                self.result_dir / "randomized" / f"{model_name}.csv",
                index=False
            )

            comparison.append({
                "Model": model_name,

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
            self.result_dir / "comparison" / "model_comparison.csv",
            index=False
        )

        logger.info("Tuned evaluation completed for all models.")

        return comparison_df