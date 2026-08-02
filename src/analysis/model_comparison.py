"""
Model comparison utility.

Loads experiment results and creates
a unified comparison table.
"""


from pathlib import Path
import json
import pandas as pd


class ModelComparison:
    """
    Compare performance of different ML models.
    """



    def __init__(
        self,
        result_directory="results"
    ):
        """
        Initialize comparison module.

        Parameters
        ----------
        result_directory : str
            Directory containing saved results.
        """

        self.result_directory = Path(
            result_directory
        )



    def load_results(self):
        """
        Load all JSON result files.

        Returns
        -------
        list
            List of experiment results.
        """

        results = []


        for file in self.result_directory.glob(
            "*.json"
        ):

            with open(
                file,
                "r"
            ) as f:

                results.append(
                    json.load(f)
                )


        return results



    def create_comparison_table(self):
        """
        Create model comparison dataframe.

        Returns
        -------
        pandas.DataFrame
        """

        results = self.load_results()


        comparison = []


        for result in results:


            row = {

                "Model":
                    result["model"],


                "LOCO_RMSE":
                    result["loco"]
                    ["summary"]
                    ["mean_RMSE"],


                "LOCO_MAE":
                    result["loco"]
                    ["summary"]
                    ["mean_MAE"],


                "LOCO_R2":
                    result["loco"]
                    ["summary"]
                    ["mean_R2"],



                "STRATIFIED_RMSE":
                    result["stratified"]
                    ["summary"]
                    ["mean_RMSE"],


                "STRATIFIED_MAE":
                    result["stratified"]
                    ["summary"]
                    ["mean_MAE"],


                "STRATIFIED_R2":
                    result["stratified"]
                    ["summary"]
                    ["mean_R2"]

            }


            comparison.append(
                row
            )


        return pd.DataFrame(
            comparison
        )



    def rank_models(
        self,
        metric="LOCO_RMSE"
    ):
        """
        Rank models based on selected metric.

        Parameters
        ----------
        metric : str
            Metric used for ranking.

        Returns
        -------
        pandas.DataFrame
        """

        df = self.create_comparison_table()


        ascending = True


        if "R2" in metric:

            ascending = False



        return df.sort_values(
            by=metric,
            ascending=ascending
        )