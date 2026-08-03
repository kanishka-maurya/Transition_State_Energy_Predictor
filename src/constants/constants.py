"""
Application-wide constants.

Contains:
1. Model names
2. Evaluation metrics
3. Hyperparameter search space ranges
"""

# ==========================================================
# Model Names
# ==========================================================

LINEAR_REGRESSION = "linear_regression"
RIDGE = "ridge"
LASSO = "lasso"
SVR = "svr"
RANDOM_FOREST = "random_forest"
XGBOOST = "xgboost"
LIGHTGBM = "lightgbm"
CATBOOST = "catboost"
MLP = "mlp"


SUPPORTED_MODELS = {

    LINEAR_REGRESSION,
    RIDGE,
    LASSO,
    SVR,
    RANDOM_FOREST,
    XGBOOST,
    LIGHTGBM,
    CATBOOST,
    MLP

}


# ==========================================================
# Optuna Trials
# ==========================================================

OPTUNA_TRIALS = 100


# ==========================================================
# Evaluation Metrics
# ==========================================================

MAE = "MAE"
RMSE = "RMSE"
R2 = "R2"


SUPPORTED_METRICS = {

    MAE,
    RMSE,
    R2

}


# ==========================================================
# Optimization Metric
# ==========================================================

OPTIMIZATION_METRIC = "RMSE"

# ==========================================================
# Random Forest
# ==========================================================

RF_N_ESTIMATORS = (100, 500)
RF_MAX_DEPTH = (3, 20)
RF_MIN_SAMPLES_SPLIT = (2, 10)
RF_MIN_SAMPLES_LEAF = (1, 5)
RF_MAX_FEATURES = [

    "sqrt",

    "log2",

    None

]


# ==========================================================
# Ridge
# ==========================================================

RIDGE_ALPHA = (1e-4, 100)


# ==========================================================
# Lasso
# ==========================================================

LASSO_ALPHA = (1e-4, 10)
LASSO_MAX_ITER = (2000, 10000)


# ==========================================================
# SVR
# ==========================================================

SVR_C = (0.1, 100)
SVR_EPSILON = (0.001, 1.0)
SVR_KERNELS = [

    "rbf",

    "poly",

    "sigmoid"

]
SVR_GAMMA = [

    "scale",

    "auto"

]


# ==========================================================
# XGBoost
# ==========================================================

XGB_N_ESTIMATORS = (100, 500)
XGB_MAX_DEPTH = (3, 10)
XGB_LEARNING_RATE = (0.01, 0.3)
XGB_SUBSAMPLE = (0.5, 1.0)
XGB_COLSAMPLE_BYTREE = (0.5, 1.0)
XGB_GAMMA = (0, 5)


# ==========================================================
# LightGBM
# ==========================================================

LGB_N_ESTIMATORS = (100, 500)
LGB_MAX_DEPTH = (3, 10)
LGB_NUM_LEAVES = (20, 100)
LGB_LEARNING_RATE = (0.01, 0.3)
LGB_SUBSAMPLE = (0.5, 1.0)
LGB_COLSAMPLE_BYTREE = (0.5, 1.0)


# ==========================================================
# CatBoost
# ==========================================================

CAT_ITERATIONS = (100, 500)
CAT_DEPTH = (3, 10)
CAT_LEARNING_RATE = (0.01, 0.3)
CAT_L2_LEAF_REG = (1, 10)


# ==========================================================
# MLP
# ==========================================================

MLP_HIDDEN_LAYER_SIZES = [

    (32,),

    (64,),

    (128,),

    (64, 32),

    (128, 64)

]
MLP_ACTIVATIONS = [

    "relu",

    "tanh"

]
MLP_ALPHA = (1e-5, 1e-1)
MLP_LEARNING_RATE = (1e-4, 1e-2)
MLP_MAX_ITER = 1000


DEFAULT_RANDOM_SEED = 42


# ==========================================================
# Structural Descriptors
# ==========================================================

STRUCTURAL_DESCRIPTOR_COLUMNS = [

    "t_n_c",
    "t_n_h",
    "t_n_o",
    "mw",
    "logp",
    "balaban",
    "hall"

]


# ==========================================================
# Molecular Fingerprints
# ==========================================================

BOND_COLUMNS = [

    "O0", "O1", "C0", "C1", "C2", "C3",
    "C-H", "C-O0", "C-O1", "C=O", "O-H",
    "C0-C0", "C0-C1", "C0-C2", "C0-C3", "C1-C1", "C1-C2"

]


# ==========================================================
# Master Dataset Column Renaming
# ==========================================================

MASTER_COLUMN_RENAME_MAP = {

    "catalyst": "Catalyst",
    "reaction": "Reaction",
    "direction": "Direction",
    "Pauling_EN": "pauling_electronegativity",
    "Allen_EN": "allen_en",

}