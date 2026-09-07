from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.data.split_builder import SplitBuilder
from src.tuning.loco.loco_tuner import LOCOTuner
from src.tuning.params_store import ParamsStore
from src.constants.constants import SUPPORTED_MODELS
from config.experiment_config import (
    RESULT_CONFIG,
    DATA_CONFIG,
    SELECTED_NUMERICAL_FEATURES,
    TUNING_CONFIG,
    MODEL_CONFIG,
    REPRODUCIBILITY_CONFIG
)
from src.utils.logger import Logger

logger = Logger.get_logger()


def _ensure_sqlite_dir_exists(storage_url):
    """
    Optuna/SQLAlchemy will NOT create missing parent directories for a
    sqlite:/// storage path. This creates that folder up front so
    optuna.create_study(..., storage=...) doesn't fail with
    "unable to open database file".
    """

    if not storage_url.startswith("sqlite"):
        return

    db_path = urlparse(storage_url).path.lstrip("/")
    db_dir = Path(db_path).parent

    if str(db_dir) not in ("", "."):
        db_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Ensured Optuna storage directory exists: {db_dir}")


def main():

    df = pd.read_csv(DATA_CONFIG["dataset_path"])

    logger.info(
        f"Loaded dataset with shape {df.shape} from "
        f"{DATA_CONFIG['dataset_path']}"
    )

    builder = SplitBuilder(
        df=df,
        feature_cols=SELECTED_NUMERICAL_FEATURES,
        target_col=DATA_CONFIG["target_column"],
        catalyst_col=DATA_CONFIG["catalyst_column"]
    )

    loco_splits = builder.get_loco_splits()

    logger.info(f"Built {len(loco_splits)} LOCO folds.")

    params_store = ParamsStore(base_dir=RESULT_CONFIG["result_directory"])

    _ensure_sqlite_dir_exists(REPRODUCIBILITY_CONFIG["optuna_storage"])

    model_names = list(SUPPORTED_MODELS)

    # Single-stage tuning: each Optuna trial is scored by its mean
    # metric across ALL 5 LOCO folds, so the winning params are
    # already the best-generalizing set -- no separate selection pass.
    tuner = LOCOTuner(
        loco_splits=loco_splits,
        model_names=model_names,
        optimization_metric=TUNING_CONFIG["optimization_metric"],
        n_trials=TUNING_CONFIG.get("n_trials", 50),
        storage=REPRODUCIBILITY_CONFIG["optuna_storage"],
        params_store=params_store
    )

    final_results = tuner.run()

    for model_name, result in final_results.items():
        logger.info(
            f"FINAL | Model={model_name} | "
            f"Mean {TUNING_CONFIG['optimization_metric']}="
            f"{result['mean_score']:.4f} | "
            f"Folds={result['n_folds']}"
        )


if __name__ == "__main__":
    main()