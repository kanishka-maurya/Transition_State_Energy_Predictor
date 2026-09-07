import pandas as pd
from src.models.model_factory import ModelFactory
from src.evaluation.model_evaluator import ModelEvaluator
from cross_validation.base_cv import BaseExperiment
from src.utils.logger import Logger
from src.preprocessing.preprocessing import Preprocessor

logger = Logger.get_logger()


class LOCOExperiment(BaseExperiment):
    """
    Leave-One-Catalyst-Out evaluation.

    Each catalyst is kept completely unseen during testing.
    """

    def __init__(
        self,
        data,
        catalyst_column,
        target_column,
        model_name,
        best_params=None
    ):

        super().__init__(
            model_name,
            optimization_metric=None,
            n_trials=None
        )

        self.data = data
        self.catalyst_column = catalyst_column
        self.target_column = target_column
        self.best_params = best_params or {}

        logger.info(
            f"Initialized LOCOExperiment | "
            f"Model={self.model_name}"
        )

    def run(self):

        logger.info(
            "Starting Leave-One-Catalyst-Out evaluation."
        )

        results = []

        catalysts = (
            self.data[self.catalyst_column]
            .dropna()
            .unique()
        )

        logger.info(
            f"Found {len(catalysts)} catalysts."
        )

        for catalyst in catalysts:

            print(
                f"Evaluating catalyst: {catalyst}"
            )

            logger.info(
                f"Evaluating catalyst: {catalyst}"
            )

            train = self.data[
                self.data[self.catalyst_column] != catalyst
            ]

            test = self.data[
                self.data[self.catalyst_column] == catalyst
            ]

            logger.info(
                f"Training samples: {len(train)} | "
                f"Testing samples: {len(test)}"
            )

            X_train = train.drop(
                columns=[
                    self.target_column,
                    self.catalyst_column
                ]
            ).reset_index(drop=True)

            X_test = test.drop(
                columns=[
                    self.target_column,
                    self.catalyst_column
                ]
            ).reset_index(drop=True)

            y_train = train[
                self.target_column
            ].reset_index(drop=True)

            y_test = test[
                self.target_column
            ].reset_index(drop=True)

            print("\n========== TARGET DEBUG ==========")
            print("target_column:", self.target_column)
            print("target_column type:", type(self.target_column))

            print("y_train type:", type(y_train))
            print("y_train shape:", y_train.shape)

            print("y_test type:", type(y_test))
            print("y_test shape:", y_test.shape)

            if isinstance(y_train, pd.DataFrame):
                print("y_train columns:", y_train.columns.tolist())

            print("==================================\n")
            # -------------------------
            # Preprocessing
            # -------------------------

            preprocessor = Preprocessor(
                self.model_name
            )

            X_train, X_test = (
                preprocessor.fit_transform_split(
                    X_train,
                    X_test
                )
            )

            # -------------------------
            # Model
            # -------------------------

            model = ModelFactory.create(
                self.model_name,
                **self.best_params
            )

            # -------------------------
            # Evaluation
            # -------------------------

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
                f"Metrics for catalyst {catalyst}: "
                f"{metrics}"
            )

            metrics["catalyst"] = catalyst

            results.append(metrics)

        results_df = pd.DataFrame(results)

        logger.info(
            "LOCO evaluation completed."
        )

        logger.info(
            f"Mean Metrics: "
            f"{self.create_summary(results_df)}"
        )

        return {

            "experiment": "LOCO",
            "results": results_df,
            "summary": self.create_summary(
                results_df
            )
        }