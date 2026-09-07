import pandas as pd
from sklearn.model_selection import KFold
from src.models.model_factory import ModelFactory
from src.evaluation.model_evaluator import ModelEvaluator
from cross_validation.base_cv import BaseExperiment
from src.utils.logger import Logger
from src.preprocessing.preprocessing import Preprocessor

logger = Logger.get_logger()


class RandomizedExperiment(BaseExperiment):
    """
    Performs standard (randomized) K-Fold evaluation.

    Rows are shuffled and split into K folds without any
    stratification. Optionally excludes a grouping column
    (e.g. catalyst) from the model features if provided.
    """

    def __init__(
        self,
        data,
        target_column,
        model_name,
        best_params,
        exclude_column=None,
        n_splits=5
    ):

        super().__init__(
            model_name,
            optimization_metric=None,
            n_trials=None
        )

        self.data = data
        self.target_column = target_column
        self.best_params = best_params
        self.exclude_column = exclude_column
        self.n_splits = n_splits

        logger.info(
            f"Initialized RandomizedExperiment | "
            f"Model={self.model_name} | "
            f"Splits={self.n_splits}"
        )

    def run(self):

        logger.info(
            f"Starting Randomized {self.n_splits}-Fold evaluation."
        )

        results = []

        print(
            f"\nRunning Randomized {self.n_splits}-Fold "
            f"Experiment: {self.model_name}"
        )

        # -------------------------------------------------
        # Prepare X and y
        # -------------------------------------------------

        drop_columns = [self.target_column]

        if self.exclude_column is not None:
            drop_columns.append(self.exclude_column)

        X = self.data.drop(
            columns=drop_columns
        )

        y = self.data[
            self.target_column
        ]

        logger.info(
            f"Dataset shape: {X.shape}"
        )

        # -------------------------------------------------
        # Randomized K-Fold
        # -------------------------------------------------

        kf = KFold(

            n_splits=self.n_splits,
            shuffle=True,
            random_state=42

        )

        for fold, (train_idx, test_idx) in enumerate(
            kf.split(X),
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
            "Randomized evaluation completed."
        )

        logger.info(
            f"Summary Metrics: "
            f"{self.create_summary(results_df)}"
        )

        return {

            "experiment":
                "Randomized_KFold",

            "model":
                self.model_name,

            "results":
                results_df,

            "summary":
                self.create_summary(results_df)

        }