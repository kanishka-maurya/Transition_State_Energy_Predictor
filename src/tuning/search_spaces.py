from src.constants.constants import *
from src.utils.logger import Logger

logger = Logger.get_logger()


class SearchSpace:
    """
    Factory class for generating Optuna hyperparameter search spaces.
    """

    SEARCH_SPACES = {}

    @staticmethod
    def get_search_space(trial, model_name):
        """
        Return the hyperparameter search space for the given model.

        Parameters
        ----------
        trial : optuna.Trial
            Current Optuna trial.

        model_name : str
            Name of the machine learning model.

        Returns
        -------
        dict
            Sampled hyperparameters.
        """

        model_name = model_name.lower()

        logger.info(
            f"Generating search space for model: {model_name} "
            f"(Trial {trial.number})"
        )

        if model_name not in SearchSpace.SEARCH_SPACES:
            logger.error(
                f"Unsupported model '{model_name}'."
            )
            raise ValueError(
                f"Unsupported model '{model_name}'. "
                f"Supported models: {sorted(SUPPORTED_MODELS)}"
            )

        search_space_function = SearchSpace.SEARCH_SPACES[
            model_name
        ]

        params = search_space_function(trial)

        logger.info(
            f"Trial {trial.number} parameters: {params}"
        )

        return params

    # ==========================================================
    # Individual Search Spaces
    # ==========================================================

    @staticmethod
    def _linear_regression(trial):
        return {}

    @staticmethod
    def _ridge(trial):
        return {
            "alpha": trial.suggest_float(
                "alpha",
                *RIDGE_ALPHA,
                log=True
            )
        }

    @staticmethod
    def _lasso(trial):
        return {
            "alpha": trial.suggest_float(
                "alpha",
                *LASSO_ALPHA,
                log=True
            ),

            "max_iter": trial.suggest_int(
                "max_iter",
                *LASSO_MAX_ITER
            )
        }

    @staticmethod
    def _svr(trial):
        return {
            "C": trial.suggest_float(
                "C",
                *SVR_C,
                log=True
            ),

            "epsilon": trial.suggest_float(
                "epsilon",
                *SVR_EPSILON,
                log=True
            ),

            "kernel": trial.suggest_categorical(
                "kernel",
                SVR_KERNELS
            ),

            "gamma": trial.suggest_categorical(
                "gamma",
                SVR_GAMMA
            )
        }

    @staticmethod
    def _random_forest(trial):
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                *RF_N_ESTIMATORS
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                *RF_MAX_DEPTH
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                *RF_MIN_SAMPLES_SPLIT
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                *RF_MIN_SAMPLES_LEAF
            ),

            "max_features": trial.suggest_categorical(
                "max_features",
                RF_MAX_FEATURES
            )
        }

    @staticmethod
    def _extra_trees(trial):
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                *EXTRA_TREES_N_ESTIMATORS
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                *EXTRA_TREES_MAX_DEPTH
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                *EXTRA_TREES_MIN_SAMPLES_SPLIT
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                *EXTRA_TREES_MIN_SAMPLES_LEAF
            ),

            "max_features": trial.suggest_categorical(
                "max_features",
                EXTRA_TREES_MAX_FEATURES
            )
        }

    @staticmethod
    def _decision_tree(trial):
        return {
            "max_depth": trial.suggest_int(
                "max_depth",
                *DECISION_TREE_MAX_DEPTH
            ),

            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                *DECISION_TREE_MIN_SAMPLES_SPLIT
            ),

            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                *DECISION_TREE_MIN_SAMPLES_LEAF
            ),

            "max_features": trial.suggest_categorical(
                "max_features",
                DECISION_TREE_MAX_FEATURES
            ),

            "criterion": trial.suggest_categorical(
                "criterion",
                DECISION_TREE_CRITERION
            )
        }

    @staticmethod
    def _xgboost(trial):
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                *XGB_N_ESTIMATORS
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                *XGB_LEARNING_RATE,
                log=True
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                *XGB_MAX_DEPTH
            ),

            "subsample": trial.suggest_float(
                "subsample",
                *XGB_SUBSAMPLE
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                *XGB_COLSAMPLE_BYTREE
            ),

            "gamma": trial.suggest_float(
                "gamma",
                *XGB_GAMMA
            )
        }

    @staticmethod
    def _lightgbm(trial):
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                *LGB_N_ESTIMATORS
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                *LGB_LEARNING_RATE,
                log=True
            ),

            "num_leaves": trial.suggest_int(
                "num_leaves",
                *LGB_NUM_LEAVES
            ),

            "max_depth": trial.suggest_int(
                "max_depth",
                *LGB_MAX_DEPTH
            ),

            "subsample": trial.suggest_float(
                "subsample",
                *LGB_SUBSAMPLE
            ),

            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                *LGB_COLSAMPLE_BYTREE
            )
        }

    @staticmethod
    def _catboost(trial):
        return {
            "iterations": trial.suggest_int(
                "iterations",
                *CAT_ITERATIONS
            ),

            "learning_rate": trial.suggest_float(
                "learning_rate",
                *CAT_LEARNING_RATE,
                log=True
            ),

            "depth": trial.suggest_int(
                "depth",
                *CAT_DEPTH
            ),

            "l2_leaf_reg": trial.suggest_float(
                "l2_leaf_reg",
                *CAT_L2_LEAF_REG
            )
        }

    @staticmethod
    def _mlp(trial):
        return {
            "hidden_layer_sizes": trial.suggest_categorical(
                "hidden_layer_sizes",
                MLP_HIDDEN_LAYER_SIZES
            ),

            "activation": trial.suggest_categorical(
                "activation",
                MLP_ACTIVATIONS
            ),

            "alpha": trial.suggest_float(
                "alpha",
                *MLP_ALPHA,
                log=True
            ),

            "learning_rate_init": trial.suggest_float(
                "learning_rate_init",
                *MLP_LEARNING_RATE,
                log=True
            ),

            "max_iter": MLP_MAX_ITER
        }


# ==========================================================
# Register Search Spaces
# ==========================================================

SearchSpace.SEARCH_SPACES.update({

    LINEAR_REGRESSION: SearchSpace._linear_regression,
    RIDGE: SearchSpace._ridge,
    LASSO: SearchSpace._lasso,
    SVR: SearchSpace._svr,
    RANDOM_FOREST: SearchSpace._random_forest,
    EXTRA_TREES: SearchSpace._extra_trees,
    DECISION_TREE: SearchSpace._decision_tree,
    XGBOOST: SearchSpace._xgboost,
    LIGHTGBM: SearchSpace._lightgbm,
    CATBOOST: SearchSpace._catboost,
    MLP: SearchSpace._mlp

})