from sklearn.linear_model import LinearRegression
from src.models.base_model import BaseModel


class LinearRegressionModel(BaseModel):
    """
    Wrapper class for Scikit-Learn Linear Regression model.
    """

    def __init__(self, **params):
        """
        Initialize Linear Regression model.

        Parameters
        ----------
        params : dict
            Hyperparameters for LinearRegression estimator.
        """

        self.params = params

        self.model = LinearRegression(**self.params)


    def fit(self, X_train, y_train):
        """
    Train the Linear Regression model.

    Parameters
    ----------
    X_train : array-like
        Training features.

    y_train : array-like
        Target values.

    Returns
    -------
    self : LinearRegressionModel
        Returns the current wrapper object instead of the underlying
        sklearn estimator.

        Returning `self` maintains a consistent interface across all
        custom model wrappers in this project. This allows the same
        workflow to be used for Linear Regression, Random Forest,
        XGBoost, CatBoost, etc.

        If we returned `self.model`, we would expose the raw sklearn
        estimator and lose access to wrapper methods like:

        - get_params()
        - set_params()
        - get_model()

    """

        self.model.fit(X_train, y_train)

        return self


    def predict(self, X_test):
        """
        Generate predictions.

        Parameters
        ----------
        X_test : array-like
            Test features

        Returns
        -------
        predictions : array
            Predicted target values
        """

        return self.model.predict(X_test)


    def get_model(self):
        """
        Return underlying sklearn estimator.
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

        Used by hyperparameter tuning.
        """

        self.params.update(params)

        self.model.set_params(**params)

        return self