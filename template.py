import os
from pathlib import Path

# ==========================
# Directories
# ==========================

directories = [

    "config",

    "data",
    "data/raw",
    "data/interim",
    "data/final",

    "src",
    "src/data",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/tuning",
    "src/visualization",
    "src/utils",

    "experiments",

    "models",

    "results",
    "results/loco",
    "results/stratified_cv",
    "results/figures",
    "results/tables",

    "notebooks",

]

# ==========================
# Files
# ==========================

files = [

    # Root
    "README.md",
    ".gitignore",
    "requirements.txt",

    # Config
    "config/config.py",

    # Data
    "data/raw/dataset.csv",
    "data/interim/smiles.csv",
    "data/interim/structural_descriptors.csv",
    "data/interim/reaction_features.csv",
    "data/final/final_dataset.csv",

    # Experiments
    "experiments/__init__.py",
    "experiments/base_experiment.py",
    "experiments/loco_experiment.py",
    "experiments/stratified_experiment.py",
    "experiments/tuning_experiment.py",
    "experiments/result_manager.py"

    # Data Processing
    "src/__init__.py",
    "src/data/__init__.py",
    "src/data/load_data.py",
    "src/data/preprocessing.py",

    # Feature Engineering
    "src/features/__init__.py",
    "src/features/smiles_generator.py",
    "src/features/structural_descriptors.py",
    "src/features/reaction_features.py",
    "src/features/feature_merging.py",
    "src/features/feature_selection.py",

    # Constants
    "src/constants/__init__.py",
    "src/constants/constants.py"

    # Models
    "src/models/__init__.py",
    "src/models/base_model.py",
    "src/models/linear_regression.py",
    "src/models/ridge.py",
    "src/models/lasso.py",
    "src/models/svr.py",
    "src/models/random_forest.py",
    "src/models/xgboost.py",
    "src/models/lightgbm.py",
    "src/models/catboost.py",
    "src/models/mlp.py",
    "src/models/model_factory.py",
    

    # Hyperparameter Tuning
    "src/tuning/__init__.py",
    "src/tuning/tuner.py",
    "src/tuning/objective.py",
    "src/tuning/search_spaces.py"

    # Evaluation
    "src/evaluation/__init__.py",
    "src/evaluation/base_evaluator.py",
    "src/evaluation/loco.py",
    "src/evaluation/stratified_cv.py",
    "src/evaluation/metrics.py",

    # Visualization
    "src/visualization/__init__.py",
    "src/visualization/model_plots.py",
    "src/visualization/feature_importance.py",
    "src/visualization/shap_analysis.py",

    # Utilities
    "src/utils/__init__.py",
    "src/utils/logger.py",
    "src/utils/helper.py",

]

# ==========================
# Create Directories
# ==========================

for directory in directories:
    Path(directory).mkdir(parents=True, exist_ok=True)
    print(f"Created directory: {directory}")

# ==========================
# Create Files
# ==========================

for file in files:
    filepath = Path(file)

    # Ensure parent directory exists
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Create file only if it doesn't exist
    if not filepath.exists():
        filepath.touch()
        print(f"Created file: {file}")
    else:
        print(f"File already exists: {file}")

print("\n✅ Project template created successfully!")