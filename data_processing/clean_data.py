"""
Data cleaning module.

Responsible for:
- Validating required columns
- Removing duplicate rows
- Removing completely empty rows
- Removing rows containing missing values
"""


from src.utils.logger import Logger


logger = Logger.get_logger()


class DataCleaner:
    """
    Cleans raw datasets before feature engineering.

    Notes
    -----
    This class intentionally does not perform any
    imputation. Any row containing missing values
    is removed from the dataset.
    """


    def __init__(
        self,
        required_columns=None
    ):
        """
        Initialize DataCleaner.

        Parameters
        ----------
        required_columns : list, optional
            Columns that must exist in the dataset.
        """

        self.required_columns = required_columns or []


    def clean(
        self,
        data
    ):
        """
        Clean the dataset.

        Parameters
        ----------
        data : pandas.DataFrame
            Raw dataset.

        Returns
        -------
        pandas.DataFrame
            Cleaned dataset.
        """

        logger.info("Starting data cleaning.")

        data = data.copy()

        # -----------------------------------------
        # Validate required columns
        # -----------------------------------------

        self._validate_columns(data)

        # -----------------------------------------
        # Remove duplicate rows
        # -----------------------------------------

        data = self._remove_duplicates(data)

        # -----------------------------------------
        # Remove completely empty rows
        # -----------------------------------------

        data = self._remove_empty_rows(data)

        # -----------------------------------------
        # Remove rows containing missing values
        # -----------------------------------------

        data = self._remove_missing_rows(data)

        logger.info(
            f"Data cleaning completed. Final shape: {data.shape}"
        )

        return data


    def _validate_columns(
        self,
        data
    ):
        """
        Validate that all required columns exist.

        Parameters
        ----------
        data : pandas.DataFrame

        Raises
        ------
        ValueError
            If any required column is missing.
        """

        missing_columns = [

            column

            for column in self.required_columns

            if column not in data.columns

        ]

        if missing_columns:

            raise ValueError(

                f"Missing required columns: {missing_columns}"

            )

        logger.info(
            "Required column validation completed."
        )


    def _remove_duplicates(
        self,
        data
    ):
        """
        Remove duplicate rows.

        Parameters
        ----------
        data : pandas.DataFrame

        Returns
        -------
        pandas.DataFrame
        """

        before = len(data)

        data = data.drop_duplicates()

        removed = before - len(data)

        logger.info(
            f"Removed {removed} duplicate rows."
        )

        return data


    def _remove_empty_rows(
        self,
        data
    ):
        """
        Remove completely empty rows.

        Parameters
        ----------
        data : pandas.DataFrame

        Returns
        -------
        pandas.DataFrame
        """

        before = len(data)

        data = data.dropna(
            how="all"
        )

        removed = before - len(data)

        logger.info(
            f"Removed {removed} completely empty rows."
        )

        return data


    def _remove_missing_rows(
        self,
        data
    ):
        """
        Remove rows containing any missing value.

        Parameters
        ----------
        data : pandas.DataFrame

        Returns
        -------
        pandas.DataFrame
        """

        before = len(data)

        data = data.dropna()

        removed = before - len(data)

        logger.info(
            f"Removed {removed} rows containing missing values."
        )

        return data