import pandas as pd
from src.correlation.pearson_correlation import NumericalFeatureSelector
from config.experiment_config import DATA_CONFIG, CATEGORICAL_COLUMNS

# Load processed data
df = pd.read_csv("artifacts/processed/final_dataset.csv")

target = DATA_CONFIG["target_column"]
categorical_columns = CATEGORICAL_COLUMNS

X = df.drop(columns=[target] + categorical_columns)
y = df[target]

# Feature Selection
selector = NumericalFeatureSelector(
    correlation_threshold=0.90,
    variance_threshold=0.0
)

X = selector.fit_transform(X)

# Add target back
df_selected = pd.concat([X, y], axis=1)

# Save filtered dataset
df_selected.to_csv(
    "artifacts/processed/selected_features.csv",
    index=False
)

# Save reports
selector.summary()
selector.save_removed_features()
selector.plot_heatmap()

print("\nFeature selection completed successfully!")