from src.config.experiment_config import (
    MODEL_CONFIG,
    TUNING_CONFIG,
    EVALUATION_CONFIG,
    DATA_CONFIG,
    REPRODUCIBILITY_CONFIG
)


from src.utils.logger import Logger
from src.utils.random_seed import set_seed
from experiments.tuning_experiment import TuningExperiment
from experiments.loco_experiment import LOCOExperiment
from experiments.stratified_experiment import StratifiedExperiment
from experiments.result_manager import ResultManager


logger = Logger.get_logger()


def run_pipeline():

    """
    Execute complete ML experiment pipeline.
    """

    logger.info(
        "Starting experiment pipeline"
    )

    # Set seed

    set_seed(
        REPRODUCIBILITY_CONFIG[
            "random_seed"
        ]
    )


    logger.info(
        "Random seed initialized"
    )


    # Load dataset
    # Data loading will be connected
    # after we create data processing module

    data = None

    for model_name in MODEL_CONFIG["models"]:
        logger.info(
            f"Running model: {model_name}"
        )


        # -------------------------------
        # Hyperparameter tuning
        # -------------------------------


        tuning = TuningExperiment(
            model_name=model_name,
            X_train=None,
            y_train=None,
            X_valid=None,
            y_valid=None,
            optimization_metric=
                TUNING_CONFIG[
                    "optimization_metric"
                ],
            n_trials=
                TUNING_CONFIG[
                    "n_trials"
                ]
        )

        tuning_result = tuning.run()

        best_params = tuning_result[
            "best_params"
        ]


        # -------------------------------
        # LOCO Evaluation
        # -------------------------------


        if "loco" in EVALUATION_CONFIG["strategies"]:


            loco = LOCOExperiment(

                data=data,

                catalyst_column=
                    DATA_CONFIG[
                        "catalyst_column"
                    ],

                target_column=
                    DATA_CONFIG[
                        "target_column"
                    ],

                model_name=model_name,

                best_params=best_params

            )

            loco_result = loco.run()


        # -------------------------------
        # Stratified Evaluation
        # -------------------------------


        if "stratified" in EVALUATION_CONFIG["strategies"]:


            stratified = StratifiedExperiment(

                data=data,

                stratify_column=
                    DATA_CONFIG[
                        "catalyst_column"
                    ],

                target_column=
                    DATA_CONFIG[
                        "target_column"
                    ],

                model_name=model_name,

                best_params=best_params,

                n_splits=
                    EVALUATION_CONFIG[
                        "n_splits"
                    ]

            )

            stratified_result = stratified.run()


        # -------------------------------
        # Save Results
        # -------------------------------


        ResultManager.save_result(

            {

            "model":
                model_name,

            "tuning":
                tuning_result,

            "loco":
                loco_result,

            "stratified":
                stratified_result

            },

            file_path=
            f"results/{model_name}.json"

        )


    logger.info(
        "Experiment pipeline completed"
    )


if __name__ == "__main__":

    run_pipeline()