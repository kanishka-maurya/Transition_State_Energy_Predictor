import pandas as pd
from abc import ABC, abstractmethod



class BaseExperiment(ABC):
    """
    Abstract base class for experiments.
    """


    def __init__(
        self,
        model_name,
        optimization_metric,
        n_trials
    ):

        self.model_name = model_name
        self.optimization_metric = optimization_metric
        self.n_trials = n_trials


    def create_summary(
        self,
        results_df
    ):
        """
        Calculate mean and standard deviation
        of experiment metrics.

        Parameters
        ----------
        results_df : pandas.DataFrame
            Results from folds/catalysts.

        Returns
        -------
        dict
            Summary statistics.
        """


        summary = {

            "mean_MAE":
                results_df["MAE"].mean(),

            "std_MAE":
                results_df["MAE"].std(),


            "mean_RMSE":
                results_df["RMSE"].mean(),

            "std_RMSE":
                results_df["RMSE"].std(),


            "mean_R2":
                results_df["R2"].mean(),

            "std_R2":
                results_df["R2"].std()

        }


        return summary



    @abstractmethod
    def run(self):
        """
        Execute experiment.
        """

        pass