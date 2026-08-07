from src.evaluation.metrics import calculate_metrics
from src.utils.logger import Logger

logger = Logger.get_logger()

class ModelEvaluator:
    """
    Generic evaluator for a single train-test split.

    The experiment layer is responsible for:
    - creating the train/test split
    - defining the validation strategy
      (LOCO, Stratified K-Fold, etc.)

    This class only:
    - trains the model
    - generates predictions
    - calculates evaluation metrics
    """

    def __init__(
        self,
        X_train,
        y_train,
        X_test,
        y_test
    ):
        """
        Initialize Model evaluator.

        Parameters
        ----------
        X_train : dataframe
            Training features.

        y_train : series
            Training target values.

        X_test : dataframe
            Validation/test features.

        y_test : series
            Validation/test target values.
        """

        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test

    def evaluate(self, model):
        """
        Evaluate a model on a single split.

        Parameters
        ----------
        model : BaseModel
            Model wrapper object implementing fit() and predict().

        Returns
        -------
        dict
            Dictionary containing evaluation metrics.
        """
        logger.info("Training model for evaluation.")
        logger.info(
        f"Training {model.__class__.__name__}"
        )
        logger.info(
            f"Train samples: {len(self.X_train)} | "
            f"Test samples: {len(self.X_test)}"
        )
       
        # Train model on training data
        model.fit(
            self.X_train,
            self.y_train
        )

        logger.info("Training completed.")
        logger.info("Generating predictions.")
        
        # Generate predictions on validation/test data
        y_pred = model.predict(
            self.X_test
        )
        
        # Calculate evaluation metrics
        metrics = calculate_metrics(
            self.y_test,
            y_pred
        )

        logger.info(
        "Evaluation Results -> "
        f"MAE: {metrics['MAE']:.4f}, "
        f"RMSE: {metrics['RMSE']:.4f}, "
        f"R2: {metrics['R2']:.4f}"
        ) 

        return metrics