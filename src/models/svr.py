from sklearn.svm import SVR

from src.models.base_model import BaseModel


class SVRModel(BaseModel):
    """
    Wrapper class for Scikit-Learn Support Vector Regression model.
    """

    def __init__(self, **params):
        """
        Initialize Support Vector Regression model.

        Parameters
        ----------
        params : dict
            Hyperparameters for sklearn SVR estimator.
        """

        self.params = params
        self.model = SVR(**self.params)


    def fit(self, X_train, y_train):
        """
        Train the SVR model.
        """

        self.model.fit(X_train, y_train)

        return self


    def predict(self, X_test):
        """
        Generate predictions using trained SVR model.
        """

        return self.model.predict(X_test)


    def get_model(self):
        """
        Return underlying sklearn SVR estimator.
        """

        return self.model


    def get_params(self):
        """
        Return model parameters.
        """

        return self.params


    def set_params(self, **params):
        """
        Update SVR parameters.
        """

        self.params.update(params)
        self.model.set_params(**params)

        return self