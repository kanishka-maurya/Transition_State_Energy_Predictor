import pandas as pd
from data_processing.load_data import DataLoader
from config.experiment_config import (
    DATA_CONFIG,
    SELECTED_NUMERICAL_FEATURES,   # your decorrelated feature list
    RESULT_CONFIG
)
from experiments.ensemble_experiment import EnsembleExperiment

# Load dataset
data = DataLoader.load(
    DATA_CONFIG["dataset_path"]
)

dataset = data[
    SELECTED_NUMERICAL_FEATURES
    + [DATA_CONFIG["target_column"]]
    + [DATA_CONFIG["catalyst_column"]]
].copy()

# Comparison table already produced by your decorrelated baseline run
# (results/decorrelated/comparison/model_comparison.csv)
comparison_df = pd.read_csv(
    "results/decorrelated/comparison/model_comparison.csv"
)

experiment = EnsembleExperiment(
    data=dataset,
    target_column=DATA_CONFIG["target_column"],
    catalyst_column=DATA_CONFIG["catalyst_column"],
    comparison_df=comparison_df,
    top_ks=(5, 3, 2),
    ensemble_types=("voting", "stacking"),
    result_dir=RESULT_CONFIG["result_directory"]
)

comparison = experiment.run()

print(comparison)