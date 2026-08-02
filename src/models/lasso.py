from sklearn.linear_model import Lasso
from src.models.base_model import BaseModel


class LassoModel(BaseModel):
    """
    Wrapper class for Scikit-Learn Lasso Regression model.
    """


    def __init__(self, **params):
        """
        Initialize Lasso Regression model.

        Parameters
        ----------
        params : dict
            Hyperparameters for sklearn Lasso estimator.

        Example
        -------
        LassoModel(
            alpha=0.1,
            max_iter=10000
        )
        """

        self.params = params

        self.model = Lasso(**self.params)


    def fit(self, X_train, y_train):
        """
        Train the Lasso model.

        Parameters
        ----------
        X_train : array-like
            Training features.

        y_train : array-like
            Target values.

        Returns
        -------
        self : LassoModel
            Returns current wrapper object.
        """

        self.model.fit(X_train, y_train)

        return self


    def predict(self, X_test):
        """
        Generate predictions.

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
        Return underlying sklearn Lasso estimator.
        """

        return self.model


    def get_params(self):
        """
        Return model parameters.
        """

        return self.params


    def set_params(self, **params):
        """
        Update model parameters.

        Used during hyperparameter tuning.
        """

        self.params.update(params)

        self.model.set_params(**params)

        return self