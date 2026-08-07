"""
Central logging utility.

Provides a unified logger for the entire ML pipeline.

Used by:
- Tuning
- Experiments
- Evaluation
- Result management
"""


import logging
from pathlib import Path



class Logger:
    """
    Singleton logger class.

    Ensures that the project uses
    a single consistent logger instance.
    """
    _logger = None

    @classmethod
    def get_logger(
        cls,
        name="TransitionStateEnergyPrediction"
    ):
        """
        Create or return project logger.

        Parameters
        ----------
        name : str
            Logger name.

        Returns
        -------
        logging.Logger
            Configured logger instance.
        """
        # Return existing logger
        # if already created
        if cls._logger is not None:
            return cls._logger

        # Create log directory
        log_directory = Path(
            "logs"
        )

        log_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        # Create logger
        logger = logging.getLogger(
            name
        )

        logger.setLevel(
            logging.INFO
        )

        # Prevent duplicate logs
        logger.propagate = False

        # Formatting style
        formatter = logging.Formatter(

            fmt=(
                "%(asctime)s | "
                "%(levelname)s | "
                "%(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S"

        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(
            logging.INFO
        )
        console_handler.setFormatter(
            formatter
        )

        # File handler
        file_handler = logging.FileHandler(
            filename=
            log_directory / "experiment.log",
            mode="a"
        )

        file_handler.setLevel(
            logging.INFO
        )

        file_handler.setFormatter(
            formatter
        )

        # Attach handlers
        logger.addHandler(
            console_handler
        )

        logger.addHandler(
            file_handler
        )

        # Store logger instance
        cls._logger = logger

        return logger