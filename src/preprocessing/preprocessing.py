from sklearn.preprocessing import StandardScaler
from src.constants.constants import (
    LINEAR_REGRESSION,
    RIDGE,
    LASSO,
    SVR,
    MLP
)
from src.utils.logger import Logger

logger = Logger.get_logger()

ENSEMBLE = "ensemble"

class Preprocessor:
    """
    Handles feature preprocessing for machine learning models.

    Currently supports:
    - Standard scaling for models that require it.

    Tree-based models are returned unchanged.
    """

    MODELS_REQUIRING_SCALING = {
        LINEAR_REGRESSION,
        RIDGE,
        LASSO,
        SVR,
        MLP,
        ENSEMBLE
    }

    def __init__(self, model_name):
        """
        Initialize the preprocessor.

        Parameters
        ----------
        model_name : str
            Name of the machine learning model.
        """

        self.model_name = model_name.lower()
        self.scaler = None

        logger.info(
            f"Initialized Preprocessor for model: {self.model_name}"
        )

    def requires_scaling(self):
        """
        Check whether the selected model requires scaling.

        Returns
        -------
        bool
        """

        scaling_required = (
            self.model_name
            in self.MODELS_REQUIRING_SCALING
        )

        logger.info(
            f"Scaling required for {self.model_name}: "
            f"{scaling_required}"
        )

        return scaling_required

    def fit_transform(self, X_train):
        """
        Fit preprocessing on training data and transform it.

        Parameters
        ----------
        X_train : pandas.DataFrame

        Returns
        -------
        pandas.DataFrame or numpy.ndarray
        """

        if not self.requires_scaling():

            logger.info(
                "Skipping feature scaling for training data."
            )

            return X_train

        logger.info(
            "Fitting StandardScaler on training data."
        )

        self.scaler = StandardScaler()

        X_train_scaled = self.scaler.fit_transform(
            X_train
        )

        logger.info(
            "Training data scaling completed."
        )

        return X_train_scaled

    def transform(self, X_test):
        """
        Transform unseen data.

        Parameters
        ----------
        X_test : pandas.DataFrame

        Returns
        -------
        pandas.DataFrame or numpy.ndarray
        """

        if not self.requires_scaling():

            logger.info(
                "Skipping feature scaling for test data."
            )

            return X_test

        logger.info(
            "Transforming test data using fitted scaler."
        )

        X_test_scaled = self.scaler.transform(
            X_test
        )

        logger.info(
            "Test data scaling completed."
        )

        return X_test_scaled

    def fit_transform_split(
        self,
        X_train,
        X_test
    ):
        """
        Convenience method for preprocessing
        train and test data.

        Parameters
        ----------
        X_train : pandas.DataFrame

        X_test : pandas.DataFrame

        Returns
        -------
        tuple
            (X_train_processed,
             X_test_processed)
        """

        logger.info(
            "Starting preprocessing of train-test split."
        )

        X_train = self.fit_transform(
            X_train
        )

        X_test = self.transform(
            X_test
        )

        logger.info(
            "Completed preprocessing of train-test split."
        )

        return X_train, X_test