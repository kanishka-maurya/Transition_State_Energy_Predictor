import pandas as pd
from src.models.model_factory import ModelFactory
from src.evaluation.loco import LOCOEvaluator
from experiments.base_experiment import BaseExperiment



class LOCOExperiment(BaseExperiment):


    def __init__(
        self,
        data,
        catalyst_column,
        target_column,
        model_name,
        best_params
    ):

        super().__init__(
            model_name,
            optimization_metric=None,
            n_trials=None
        )


        self.data = data

        self.catalyst_column = catalyst_column

        self.target_column = target_column

        self.best_params = best_params



    def run(self):

        results = []


        catalysts = self.data[
            self.catalyst_column
        ].unique()



        for catalyst in catalysts:


            train = self.data[
                self.data[self.catalyst_column] != catalyst
            ]


            test = self.data[
                self.data[self.catalyst_column] == catalyst
            ]



            X_train = train.drop(
                columns=[self.target_column]
            )

            y_train = train[
                self.target_column
            ]

            X_test = test.drop(
                columns=[self.target_column]
            )

            y_test = test[
                self.target_column
            ]



            evaluator = LOCOEvaluator(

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


            metrics["catalyst"] = catalyst


            results.append(metrics)



        results_df = pd.DataFrame(results)


        return {

            "experiment":"LOCO",

            "results":results_df,

            "summary":
                self.create_summary(results_df)

        }