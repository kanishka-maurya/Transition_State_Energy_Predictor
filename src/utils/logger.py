import logging
from pathlib import Path


class Logger:
    """
    Singleton logger for the entire project.

    Creates both:
    - Console logger
    - File logger

    Every module should use this logger instead of print().
    """

    _logger = None

    @classmethod
    def get_logger(
        cls,
        name="CatalystPrediction"
    ):
        """
        Return configured logger.

        Parameters
        ----------
        name : str
            Logger name.

        Returns
        -------
        logging.Logger
        """

        if cls._logger is not None:
            return cls._logger

        log_directory = Path("logs")

        log_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        logger = logging.getLogger(name)

        logger.setLevel(logging.INFO)

        logger.propagate = False

        formatter = logging.Formatter(
            fmt=(
                "%(asctime)s | "
                "%(levelname)s | "
                "%(name)s | "
                "%(message)s"
            ),
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        console_handler = logging.StreamHandler()

        console_handler.setLevel(
            logging.INFO
        )

        console_handler.setFormatter(
            formatter
        )

        file_handler = logging.FileHandler(
            log_directory / "experiment.log",
            mode="a"
        )

        file_handler.setLevel(
            logging.INFO
        )

        file_handler.setFormatter(
            formatter
        )

        logger.addHandler(
            console_handler
        )

        logger.addHandler(
            file_handler
        )

        cls._logger = logger

        return logger