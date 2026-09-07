from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge

from src.models.base_model import BaseModel


class EnsembleModel(BaseModel):
    """
    Wrapper class for Voting / Stacking ensembles built
    from already-defined base model wrappers.

    Parameters
    ----------
    base_models : list of str
        Model names (must exist in ModelFactory.MODELS)
        to combine, e.g. top-5/top-3/top-2 by R2.

    ensemble_type : str
        "voting" or "stacking".

    base_params : dict, optional
        Per-model hyperparameters, keyed by model name.
        Defaults to {} (no tuning) for every base model,
        matching the baseline experiments.

    final_estimator : sklearn estimator, optional
        Meta-model for stacking. Defaults to Ridge().
    """

    def __init__(
        self,
        base_models,
        ensemble_type="voting",
        base_params=None,
        final_estimator=None,
        **params
    ):
        # Imported here to avoid circular import
        from src.models.model_factory import ModelFactory

        self.base_models = base_models
        self.ensemble_type = ensemble_type.lower()
        self.base_params = base_params or {}
        self.params = params

        estimators = [
            (
                name,
                ModelFactory.create(
                    name,
                    **self.base_params.get(name, {})
                ).get_model()
            )
            for name in self.base_models
        ]

        if self.ensemble_type == "voting":
            self.model = VotingRegressor(
                estimators=estimators,
                **params
            )

        elif self.ensemble_type == "stacking":
            self.model = StackingRegressor(
                estimators=estimators,
                final_estimator=final_estimator or Ridge(),
                **params
            )

        else:
            raise ValueError(
                f"Unknown ensemble_type '{ensemble_type}'. "
                f"Use 'voting' or 'stacking'."
            )

    def fit(self, X_train, y_train):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.model.predict(X_test)

    def get_model(self):
        return self.model

    def get_params(self):
        return {
            "base_models": self.base_models,
            "ensemble_type": self.ensemble_type,
            "base_params": self.base_params,
            **self.params
        }

    def set_params(self, **params):
        self.params.update(params)
        self.model.set_params(**params)
        return self