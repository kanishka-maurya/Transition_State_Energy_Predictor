from src.tuning.tuner import OptunaTuner


class TuningExperiment:
    """
    Performs global hyperparameter tuning.

    The obtained parameters are used
    for all evaluation strategies.
    """



    def __init__(
        self,
        model_name,
        X_train,
        y_train,
        X_valid,
        y_valid,
        optimization_metric,
        n_trials
    ):

        self.model_name = model_name

        self.X_train = X_train

        self.y_train = y_train

        self.X_valid = X_valid

        self.y_valid = y_valid

        self.optimization_metric = optimization_metric

        self.n_trials = n_trials



    def run(self):

        tuner = OptunaTuner(

            model_name=self.model_name,

            X_train=self.X_train,

            y_train=self.y_train,

            X_valid=self.X_valid,

            y_valid=self.y_valid,

            optimization_metric=self.optimization_metric,

            n_trials=self.n_trials
        )


        best_params = tuner.optimize()


        return {

            "model": self.model_name,

            "best_params": best_params,

            "best_score": tuner.study.best_value

        }