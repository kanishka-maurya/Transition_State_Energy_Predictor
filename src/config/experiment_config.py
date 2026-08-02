"""
Experiment Configuration

This file contains experiment-specific settings.

Modify this file to run different experiments
without changing the core pipeline code.
"""


# ==========================================================
# Dataset Configuration
# ==========================================================

DATA_CONFIG = {

    # Target variable for prediction
    "target_column": "energy",


    # Catalyst/group column used in LOCO evaluation
    "catalyst_column": "catalyst",


    # Optional unique identifier column
    "id_column": "reaction_id"

}



# ==========================================================
# Model Configuration
# ==========================================================

MODEL_CONFIG = {


    # Models to be trained and compared

    "models": [
        "linear_regression",
        "ridge",
        "lasso",
        "svr",
        "random_forest",
        "xgboost",
        "lightgbm",
        "catboost",
        "mlp"

    ]

}



# ==========================================================
# Hyperparameter Optimization Configuration
# ==========================================================

TUNING_CONFIG = {


    # Number of Optuna trials

    "n_trials": 100,


    # Metric used by Optuna objective

    # Options:
    # MAE
    # RMSE
    # R2

    "optimization_metric": "RMSE",


    # Optuna experiment name

    "study_name_prefix":
        "catalyst_prediction"

}



# ==========================================================
# Evaluation Configuration
# ==========================================================

EVALUATION_CONFIG = {


    # Evaluation strategies

    "strategies": [
        "loco",
        "stratified"

    ],



    # Stratified K-Fold parameters

    "n_splits": 5,

    # Shuffle before splitting

    "shuffle": True

}



# ==========================================================
# Reproducibility Configuration
# ==========================================================

REPRODUCIBILITY_CONFIG = {


    # Global random seed

    "random_seed": 42,

    # Store Optuna database

    "optuna_storage":

        "sqlite:///optuna.db"

}



# ==========================================================
# Result Configuration
# ==========================================================

RESULT_CONFIG = {


    # Directory where results are stored

    "result_directory":

        "results",

    # Save format

    "format":

        "json"

}



# ==========================================================
# Experiment Metadata
# ==========================================================

EXPERIMENT_METADATA = {


    "experiment_name":

        "catalyst_energy_prediction",


    "description":

        "Global hyperparameter tuning followed by "
        "LOCO and Stratified K-Fold evaluation"

}