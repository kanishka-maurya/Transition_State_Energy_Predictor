import json
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np



class ResultManager:
    """
    Handles saving and loading experiment results.

    Stores:
    - experiment metadata
    - model information
    - hyperparameters
    - evaluation metrics
    - fold/catalyst results
    """



    @staticmethod
    def _convert_to_serializable(obj):
        """
        Convert ML objects into JSON compatible format.

        Handles:
        - pandas DataFrame
        - numpy values
        - nested dictionaries
        - lists
        """



        if isinstance(obj, pd.DataFrame):

            return obj.to_dict(
                orient="records"
            )



        elif isinstance(obj, pd.Series):

            return obj.to_dict()



        elif isinstance(
            obj,
            (np.integer,)
        ):

            return int(obj)



        elif isinstance(
            obj,
            (np.floating,)
        ):

            return float(obj)



        elif isinstance(obj, np.ndarray):

            return obj.tolist()



        elif isinstance(obj, dict):

            return {
                key:
                ResultManager._convert_to_serializable(value)

                for key, value in obj.items()
            }



        elif isinstance(obj, list):

            return [
                ResultManager._convert_to_serializable(item)

                for item in obj
            ]



        else:

            return obj




    @staticmethod
    def save_result(
        result,
        file_path
    ):
        """
        Save experiment result as JSON.

        Parameters
        ----------
        result : dict
            Experiment output.

        file_path : str
            Output JSON path.
        """



        file_path = Path(file_path)



        # Create parent directory

        file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )



        # Convert objects

        result = ResultManager._convert_to_serializable(
            result
        )



        # Add timestamp

        result["saved_at"] = (
            datetime.now()
            .strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        )



        with open(
            file_path,
            "w"
        ) as file:

            json.dump(
                result,
                file,
                indent=4
            )



    @staticmethod
    def load_result(
        file_path
    ):
        """
        Load saved experiment result.

        Parameters
        ----------
        file_path : str
            JSON file path.

        Returns
        -------
        dict
            Stored result.
        """



        file_path = Path(file_path)



        with open(
            file_path,
            "r"
        ) as file:

            result = json.load(file)



        return result