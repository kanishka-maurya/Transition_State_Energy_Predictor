from src.models.linear_regression import LinearRegressionModel
from src.models.ridge import RidgeModel
from src.models.lasso import LassoModel
from src.models.svr import SVRModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost import XGBoostModel
from src.models.lightgbm import LightGBMModel
from src.models.catboost import CatBoostModel
from src.models.mlp import MLPModel
from src.models.extra_trees import ExtraTreesModel
from src.models.decision_tree import DecisionTreeModel
from src.models.ensemble_model import EnsembleModel

from src.constants.constants import (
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
    DECISION_TREE,
    SUPPORTED_MODELS,
)

ENSEMBLE = "ensemble"


class ModelFactory:
    """
    Factory class for creating ML model objects.

    This class centralizes model creation logic so that
    evaluation and tuning pipelines do not need to know
    about individual model implementations.
    """

    MODELS = {
        LINEAR_REGRESSION: LinearRegressionModel,
        RIDGE: RidgeModel,
        LASSO: LassoModel,
        SVR: SVRModel,
        RANDOM_FOREST: RandomForestModel,
        XGBOOST: XGBoostModel,
        LIGHTGBM: LightGBMModel,
        CATBOOST: CatBoostModel,
        MLP: MLPModel,
        EXTRA_TREES: ExtraTreesModel,
        DECISION_TREE: DecisionTreeModel,
        ENSEMBLE: EnsembleModel
    }

    @staticmethod
    def create(model_name, **params):
        """
        Create and return a model instance.

        Parameters
        ----------
        model_name : str
            Name of the model to create.

        params : dict
            Hyperparameters for the model.

        Returns
        -------
        BaseModel
            Instance of the selected model wrapper.
        """

        model_name = model_name.lower()

        if (
            model_name not in ModelFactory.MODELS
            and model_name != ENSEMBLE
        ):
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Supported models: {sorted(SUPPORTED_MODELS)}"
            )

        if model_name == MLP:
            params = ModelFactory._resolve_mlp_params(params)

        model_class = ModelFactory.MODELS[model_name]

        return model_class(**params)

    @staticmethod
    def _resolve_mlp_params(params):
        """
        Optuna categorical choices must be plain strings to survive a
        round-trip through RDB storage (sqlite) without corruption, so
        MLP_HIDDEN_LAYER_SIZES is defined as strings like "64" or
        "128-64". Convert that string back into the tuple-of-ints
        MLPRegressor actually expects. Handles params coming from a
        fresh Optuna trial as well as params reloaded from a saved
        JSON file (ParamsStore) -- both arrive as the same string form.
        """

        hidden_layer_sizes = params.get("hidden_layer_sizes")

        if isinstance(hidden_layer_sizes, str):
            params = dict(params)
            params["hidden_layer_sizes"] = tuple(
                int(x) for x in hidden_layer_sizes.split("-")
            )

        return params