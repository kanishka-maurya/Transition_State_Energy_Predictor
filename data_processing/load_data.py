"""
Data loading module.

Responsible for loading datasets from supported file formats.

Supported formats:

- CSV
- Excel (.xlsx, .xls)
"""

from pathlib import Path
import pandas as pd

from src.utils.logger import Logger

logger = Logger.get_logger()


class DataLoader:
    """
    Utility class for loading datasets.
    """

    SUPPORTED_EXTENSIONS = {
        ".csv",
        ".xlsx",
        ".xls"
    }

    @staticmethod
    def load(file_path):
        """
        Load dataset into a pandas DataFrame.

        Parameters
        ----------
        file_path : str or Path
            Path to dataset.

        Returns
        -------
        pandas.DataFrame
            Loaded dataset.

        Raises
        ------
        FileNotFoundError
            If file does not exist.

        ValueError
            If file format is unsupported.
        """

        file_path = Path(file_path)

        logger.info(
            f"Loading dataset from: {file_path}"
        )

        if not file_path.exists():

            logger.error(
                f"Dataset not found: {file_path}"
            )

            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        if file_path.suffix.lower() not in DataLoader.SUPPORTED_EXTENSIONS:

            logger.error(
                f"Unsupported file format: {file_path.suffix}"
            )

            raise ValueError(
                f"Unsupported file format: {file_path.suffix}\n"
                f"Supported formats: {DataLoader.SUPPORTED_EXTENSIONS}"
            )

        if file_path.suffix.lower() == ".csv":

            logger.info(
                "Detected CSV file."
            )

            data = pd.read_csv(file_path)

        else:

            logger.info(
                "Detected Excel file."
            )

            data = pd.read_excel(file_path)

        logger.info(
            f"Dataset loaded successfully. "
            f"Shape: {data.shape}"
        )

        return data