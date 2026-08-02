from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression evaluation metrics.

    Parameters
    ----------
    y_true : array-like
        Actual transition state energies.

    y_pred : array-like
        Predicted transition state energies.

    Returns
    -------
    dict
        Dictionary containing MAE, RMSE and R2 score.
    """


    mae = mean_absolute_error(
        y_true,
        y_pred
    )


    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )


    r2 = r2_score(
        y_true,
        y_pred
    )


    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }