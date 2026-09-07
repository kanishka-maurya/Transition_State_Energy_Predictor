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
        RANDOM_FOREST,
        SVR,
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

    "optimization_metric":R2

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

    "optuna_storage":"sqlite:///results/tuning/optuna_loco.db"
}

# ==========================================================
# Results Configuration
# ==========================================================

RESULT_CONFIG = {

    "result_directory":"results/tuning",

    "format":"json"
}

# ==========================================================
# Experiment Metadata
# ==========================================================

EXPERIMENT_METADATA = {

    "experiment_name":"tuning",

    "description":"""
                    Global hyperparameter tuning followed by
                    LOCO and Stratified K-Fold evaluation.
                """
}

# ==========================================================
# Categorical Columns
# ==========================================================

CATEGORICAL_COLUMNS = ['catalyst', 'reaction', 'direction', 'bond_type']

# ==========================================================
# Non-Correlated Features
# ==========================================================

SELECTED_NUMERICAL_FEATURES = [
       'delta_g_rxn', 'IP', 'allen_en', 'pauling_electronegativity',
       'work_function', 'd_band_center', 'd_bandwidth', 'total_stars', 't_n_c',
       't_n_h', 't_n_o', 'sum_mw', 'sum_logp', 'sum_balaban', 'sum_hall',
       'sum_reactant_O0', 'sum_reactant_O1', 'sum_reactant_C0',
       'sum_reactant_C1', 'sum_reactant_C2', 'sum_reactant_C3',
       'sum_reactant_C-O0', 'sum_reactant_C-O1', 'sum_reactant_C=O',
       'sum_reactant_O-H', 'sum_reactant_C0-C0', 'sum_reactant_C0-C1',
       'sum_reactant_C0-C2', 'sum_reactant_C1-C1', 'sum_reactant_C1-C2',
       'sum_product_O0', 'sum_product_O1', 'sum_product_C0', 'sum_product_C1',
       'sum_product_C2', 'sum_product_C3', 'sum_product_C-O0',
       'sum_product_C-O1', 'sum_product_C=O', 'sum_product_O-H',
       'sum_product_C0-C0', 'sum_product_C0-C1', 'sum_product_C0-C2',
       'sum_product_C1-C1', 'sum_product_C1-C2'
]