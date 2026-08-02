import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.models.model_factory import ModelFactory
from src.evaluation.stratified_cv import StratifiedEvaluator
from experiments.base_experiment import BaseExperiment



class StratifiedExperiment(BaseExperiment):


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



    def run(self):

        results = []


        X = self.data.drop(
            columns=[self.target_column]
        )


        y = self.data[
            self.target_column
        ]


        labels = self.data[
            self.stratify_column
        ]



        skf = StratifiedKFold(

            n_splits=self.n_splits,

            shuffle=True,

            random_state=42

        )



        for fold,(train_idx,test_idx) in enumerate(
            skf.split(X,labels),
            start=1
        ):


            X_train = X.iloc[train_idx]

            X_test = X.iloc[test_idx]


            y_train = y.iloc[train_idx]

            y_test = y.iloc[test_idx]



            evaluator = StratifiedEvaluator(

                X_train,

                y_train,

                X_test,

                y_test

            )


            model = ModelFactory.create(

                self.model_name,

                **self.best_params

            )


            metrics = evaluator.evaluate(
                model
            )


            metrics["fold"] = fold


            results.append(metrics)



        results_df = pd.DataFrame(results)



        return {

            "experiment":"Stratified_KFold",

            "results":results_df,

            "summary":
                self.create_summary(results_df)

        }