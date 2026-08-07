"""
Experiment Configuration.

Modify this file to run different experiments
without changing pipeline code.
"""
from src.constants.constants import *

# ==========================================================
# Dataset Configuration
# ==========================================================

DATA_CONFIG = {

    "dataset_path":"artifacts/processed/final_dataset.csv",

    "target_column":"delta_g",

    "catalyst_column":"catalyst",

    "id_column":None
}

# ==========================================================
# Model Configuration
# ==========================================================

MODEL_CONFIG = {

    "models": [

        LINEAR_REGRESSION,
        RIDGE,
        LASSO,
        SVR,
        RANDOM_FOREST,
        XGBOOST,
        LIGHTGBM,
        CATBOOST,
        MLP,
        EXTRA_TREES,
        DECISION_TREE

    ]
}

# ==========================================================
# Tuning Configuration
# ==========================================================

TUNING_CONFIG = {

    "n_trials":OPTUNA_TRIALS,

    "optimization_metric":RMSE

}

# ==========================================================
# Evaluation Configuration
# ==========================================================

EVALUATION_CONFIG = {

    "strategies":[
        LOCO,
        STRATIFIED
    ],

    "n_splits":5,

    "shuffle":True
}

# ==========================================================
# Reproducibility Configuration
# ==========================================================

REPRODUCIBILITY_CONFIG = {

    "random_seed":42,

    "optuna_storage":"sqlite:///optuna.db"
}

# ==========================================================
# Results Configuration
# ==========================================================

RESULT_CONFIG = {

    "result_directory":"results/baseline_enriched",

    "format":"json"
}

# ==========================================================
# Experiment Metadata
# ==========================================================

EXPERIMENT_METADATA = {

    "experiment_name":"baseline",

    "description":"""
                    Global hyperparameter tuning followed by
                    LOCO and Stratified K-Fold evaluation.
                """
}