"""
Numerical Feature Selection

Performs:
1. Pearson Correlation Filtering
2. Variance Threshold Filtering

Only numerical columns are processed.
Categorical columns remain untouched.

"""

from __future__ import annotations

import os
from typing import List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import VarianceThreshold


class NumericalFeatureSelector:
    """
    Feature selector for numerical features.

    Steps
    -----
    1. Pearson Correlation
    2. Variance Threshold

    Categorical columns are untouched.
    """

    def __init__(
        self,
        correlation_threshold: float = 0.90,
        variance_threshold: float = 0.0,
    ):

        self.correlation_threshold = correlation_threshold
        self.variance_threshold = variance_threshold

        self.numeric_columns = None
        self.categorical_columns = None

        self.correlation_matrix = None

        self.removed_corr_features = []
        self.removed_variance_features = []

        self.selected_numeric_features = []

    # -----------------------------------------------------------

    def fit(self, X: pd.DataFrame):

        # Separate numeric and categorical columns
        self.numeric_columns = X.select_dtypes(
            include=[np.number]
        ).columns.tolist()

        self.categorical_columns = X.select_dtypes(
            exclude=[np.number]
        ).columns.tolist()

        X_num = X[self.numeric_columns].copy()

        # =======================================================
        # Pearson Correlation
        # =======================================================

        self.correlation_matrix = X_num.corr().abs()

        upper = self.correlation_matrix.where(
            np.triu(
                np.ones(self.correlation_matrix.shape),
                k=1,
            ).astype(bool)
        )

        self.removed_corr_features = [
            column
            for column in upper.columns
            if any(
                upper[column] > self.correlation_threshold
            )
        ]

        X_num = X_num.drop(
            columns=self.removed_corr_features
        )

        # =======================================================
        # Variance Threshold
        # =======================================================

        selector = VarianceThreshold(
            threshold=self.variance_threshold
        )

        selector.fit(X_num)

        kept = X_num.columns[
            selector.get_support()
        ].tolist()

        self.removed_variance_features = [
            col
            for col in X_num.columns
            if col not in kept
        ]

        self.selected_numeric_features = kept

        return self

    # -----------------------------------------------------------

    def transform(self, X: pd.DataFrame):

        numeric = X[
            self.selected_numeric_features
        ].copy()

        categorical = X[
            self.categorical_columns
        ].copy()

        return pd.concat(
            [categorical, numeric],
            axis=1
        )

    # -----------------------------------------------------------

    def fit_transform(self, X: pd.DataFrame):

        self.fit(X)

        return self.transform(X)

    # -----------------------------------------------------------

    def summary(self):

        original = (
            len(self.numeric_columns)
            + len(self.categorical_columns)
        )

        final = (
            len(self.selected_numeric_features)
            + len(self.categorical_columns)
        )

        print("=" * 70)
        print("NUMERICAL FEATURE SELECTION SUMMARY")
        print("=" * 70)

        print(f"Original Features          : {original}")
        print(f"Categorical Features       : {len(self.categorical_columns)}")
        print(f"Numeric Features           : {len(self.numeric_columns)}")

        print()

        print(f"Removed by Correlation     : {len(self.removed_corr_features)}")
        print(f"Removed by Variance        : {len(self.removed_variance_features)}")

        print()

        print(f"Final Numerical Features   : {len(self.selected_numeric_features)}")
        print(f"Final Total Features       : {final}")

    # -----------------------------------------------------------

    def save_removed_features(
        self,
        save_dir="results",
    ):

        os.makedirs(save_dir, exist_ok=True)

        pd.DataFrame(
            {
                "Correlation_Removed":
                    pd.Series(self.removed_corr_features)
            }
        ).to_csv(
            os.path.join(
                save_dir,
                "removed_by_correlation.csv",
            ),
            index=False,
        )

        pd.DataFrame(
            {
                "Variance_Removed":
                    pd.Series(self.removed_variance_features)
            }
        ).to_csv(
            os.path.join(
                save_dir,
                "removed_by_variance.csv",
            ),
            index=False,
        )

        pd.DataFrame(
            {
                "Selected_Numeric_Features":
                    pd.Series(self.selected_numeric_features)
            }
        ).to_csv(
            os.path.join(
                save_dir,
                "selected_numeric_features.csv",
            ),
            index=False,
        )

    # -----------------------------------------------------------

    def plot_heatmap(
        self,
        figsize=(16, 14),
    ):

        plt.figure(figsize=figsize)

        sns.heatmap(
            self.correlation_matrix,
            cmap="coolwarm",
            center=0,
        )

        plt.title("Pearson Correlation Matrix")

        plt.tight_layout()

        plt.show()