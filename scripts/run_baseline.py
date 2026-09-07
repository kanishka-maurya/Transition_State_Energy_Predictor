from data_processing.load_data import DataLoader
from config.experiment_config import (
    DATA_CONFIG,
    MODEL_CONFIG,
    RESULT_CONFIG,
    SELECTED_NUMERICAL_FEATURES
)
from src.utils.logger import Logger
from experiments.baseline import BaselineExperiment

logger = Logger.get_logger()

# Load dataset
data = DataLoader.load(
    DATA_CONFIG["dataset_path"]
)

# Baseline features
feature_columns = SELECTED_NUMERICAL_FEATURES

logger.info("========================================EXPERIMENT 2: CATALYST FEATURES ONLY ========================================")
experiment = BaselineExperiment(
    data=data,
    feature_columns=feature_columns,
    target_column=DATA_CONFIG["target_column"],
    catalyst_column=DATA_CONFIG["catalyst_column"],
    models=MODEL_CONFIG["models"],
    result_dir=RESULT_CONFIG["result_directory"]
)

comparison = experiment.run()

print(comparison)