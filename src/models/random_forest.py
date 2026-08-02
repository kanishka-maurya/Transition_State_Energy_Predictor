from sklearn.ensemble import RandomForestRegressor
from src.models.base_model import BaseModel


class RandomForestModel(BaseModel):
    """
    Wrapper class for Scikit-Learn Random Forest Regression model.
    """

    def __init__(self, **params):

        self.params = params

        self.model = RandomForestRegressor(**self.params)


    def fit(self, X_train, y_train):

        self.model.fit(X_train, y_train)

        return self


    def predict(self, X_test):

        return self.model.predict(X_test)


    def get_model(self):

        return self.model


    def get_params(self):

        return self.params


    def set_params(self, **params):

        self.params.update(params)

        self.model.set_params(**params)

        return self