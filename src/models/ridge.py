from sklearn.linear_model import Ridge
from src.models.base_model import BaseModel


class RidgeModel(BaseModel):
    """
    Wrapper class for Scikit-Learn Ridge Regression model.
    """


    def __init__(self, **params):
        """
        Initialize Ridge Regression model.

        Parameters
        ----------
        params : dict
            Hyperparameters for sklearn Ridge estimator.

        Example
        -------
        RidgeModel(
            alpha=1.0,
            solver="auto"
        )
        """

        self.params = params

        self.model = Ridge(**self.params)


    def fit(self, X_train, y_train):
        """
        Train the Ridge Regression model.

        Parameters
        ----------
        X_train : array-like
            Training features.

        y_train : array-like
            Target values.

        Returns
        -------
        self : RidgeModel
            Returns current wrapper object.
            
            Returning self maintains a consistent interface
            across all model wrappers in this project.
        """

        self.model.fit(X_train, y_train)

        return self


    def predict(self, X_test):
        """
        Generate predictions using the trained Ridge model.

        Parameters
        ----------
        X_test : array-like
            Test features.

        Returns
        -------
        predictions : array
            Predicted target values.
        """

        return self.model.predict(X_test)


    def get_model(self):
        """
        Return underlying sklearn Ridge estimator.

        This can be used for accessing Ridge-specific
        attributes such as coefficients.
        """

        return self.model


    def get_params(self):
        """
        Return Ridge model parameters.

        Returns
        -------
        dict
            Model hyperparameters.
        """

        return self.params


    def set_params(self, **params):
        """
        Update Ridge model parameters.

        Used during hyperparameter tuning with Optuna.

        Parameters
        ----------
        params : dict
            Updated hyperparameters.
        """

        self.params.update(params)

        self.model.set_params(**params)

        return self