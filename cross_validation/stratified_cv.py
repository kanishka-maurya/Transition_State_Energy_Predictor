import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.models.model_factory import ModelFactory
from src.evaluation.model_evaluator import ModelEvaluator
from cross_validation.base_cv import BaseExperiment
from src.utils.logger import Logger
from src.preprocessing.preprocessing import Preprocessor

logger = Logger.get_logger()


class StratifiedExperiment(BaseExperiment):
    """
    Performs Stratified K-Fold evaluation.

    The stratification column is used only for
    creating balanced folds and is NOT provided
    as a model feature.
    """

    def __init__(
        self,
        data,
        stratify_column,
        target_column,
        model_name,
        best_params,
        n_splits=5
    ):

        super().__init__(
            model_name,
            optimization_metric=None,
            n_trials=None
        )

        self.data = data
        self.stratify_column = stratify_column
        self.target_column = target_column
        self.best_params = best_params
        self.n_splits = n_splits

        logger.info(
            f"Initialized StratifiedExperiment | "
            f"Model={self.model_name} | "
            f"Splits={self.n_splits}"
        )

    def run(self):

        logger.info(
            f"Starting Stratified {self.n_splits}-Fold evaluation."
        )

        results = []

        print(
            f"\nRunning Stratified {self.n_splits}-Fold "
            f"Experiment: {self.model_name}"
        )

        # -------------------------------------------------
        # Prepare X and y
        # -------------------------------------------------

        # Remove target and stratification column
        # Catalyst is used only for splitting
        X = self.data.drop(
            columns=[
                self.target_column,
                self.stratify_column
            ]
        )

        y = self.data[
            self.target_column
        ]

        # Used only for stratified splitting
        labels = self.data[
            self.stratify_column
        ]

        logger.info(
            f"Dataset shape: {X.shape}"
        )

        # -------------------------------------------------
        # Stratified K-Fold
        # -------------------------------------------------

        skf = StratifiedKFold(

            n_splits=self.n_splits,
            shuffle=True,
            random_state=42

        )

        for fold, (train_idx, test_idx) in enumerate(
            skf.split(X, labels),
            start=1
        ):

            print(
                f"\nFold {fold}/{self.n_splits}"
            )

            logger.info(
                f"Running Fold {fold}/{self.n_splits}"
            )

            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            logger.info(
                f"Training samples: {len(X_train)} | "
                f"Testing samples: {len(X_test)}"
            )

            # -------------------------------------------------
            # Preprocessing
            # -------------------------------------------------

            preprocessor = Preprocessor(
                self.model_name
            )

            X_train, X_test = (
                preprocessor.fit_transform_split(
                    X_train,
                    X_test
                )
            )

            # -------------------------------------------------
            # Model
            # -------------------------------------------------

            model = ModelFactory.create(
                self.model_name,
                **self.best_params
            )

            # -------------------------------------------------
            # Model evaluation
            # -------------------------------------------------

            evaluator = ModelEvaluator(
                X_train,
                y_train,
                X_test,
                y_test
            )

            metrics = evaluator.evaluate(
                model
            )

            logger.info(
                f"Fold {fold} Metrics: {metrics}"
            )

            metrics["fold"] = fold

            results.append(metrics)

        # -------------------------------------------------
        # Results dataframe
        # -------------------------------------------------

        results_df = pd.DataFrame(results)

        logger.info(
            "Stratified evaluation completed."
        )

        logger.info(
            f"Summary Metrics: "
            f"{self.create_summary(results_df)}"
        )

        return {

            "experiment":
                "Stratified_KFold",

            "model":
                self.model_name,

            "results":
                results_df,

            "summary":
                self.create_summary(results_df)

        }