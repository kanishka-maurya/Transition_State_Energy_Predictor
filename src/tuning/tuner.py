import optuna
from src.constants.constants import OPTUNA_TRIALS
from src.tuning.objective import Objective



class OptunaTuner:
    """
    Wrapper around Optuna hyperparameter optimization.

    Performs global model tuning.
    """



    def __init__(
        self,
        model_name,
        X_train,
        y_train,
        X_valid,
        y_valid,
        optimization_metric,
        n_trials=OPTUNA_TRIALS
    ):

        self.model_name = model_name

        self.X_train = X_train

        self.y_train = y_train

        self.X_valid = X_valid

        self.y_valid = y_valid

        self.optimization_metric = optimization_metric

        self.n_trials = n_trials

        self.study = None



    def _get_direction(self):

        metric = self.optimization_metric.upper()


        if metric in ["MAE", "RMSE"]:
            return "minimize"


        elif metric == "R2":
            return "maximize"


        else:
            raise ValueError(
                f"Unsupported metric {metric}"
            )



    def optimize(self):
        """
        Run optimization.

        Returns
        -------
        dict
            Best parameters.
        """


        objective = Objective(

            model_name=self.model_name,

            X_train=self.X_train,

            y_train=self.y_train,

            X_valid=self.X_valid,

            y_valid=self.y_valid,

            optimization_metric=self.optimization_metric
        )



        self.study = optuna.create_study(

            study_name=
            f"{self.model_name}_{self.optimization_metric}",

            direction=self._get_direction(),

            sampler=optuna.samplers.TPESampler(
                seed=42
            ),

            storage="sqlite:///optuna.db",

            load_if_exists=True
        )



        self.study.optimize(
            objective,
            n_trials=self.n_trials
        )



        return self.study.best_params