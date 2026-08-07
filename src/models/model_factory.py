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
        DECISION_TREE: DecisionTreeModel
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

        if model_name not in ModelFactory.MODELS:
            raise ValueError(
                f"Unknown model '{model_name}'. "
                f"Supported models: {sorted(SUPPORTED_MODELS)}"
            )

        model_class = ModelFactory.MODELS[model_name]

        return model_class(**params)