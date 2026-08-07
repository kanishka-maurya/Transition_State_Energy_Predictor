import re
import pandas as pd

from src.constants.constants import (
    BOND_COLUMNS,
    MASTER_COLUMN_RENAME_MAP
)


class FingerprintFeatureMerger:
    """
    Merges molecular fingerprint features into the master
    reaction table.

    For every reaction, sums the molecular fingerprints of
    the species present on both the reactant side and the
    product side, then merges them into the master table.
    """

    def __init__(
        self,
        master_path,
        fingerprints_path,
        output_path
    ):
        """
        Initialize fingerprint feature merger.

        Parameters
        ----------
        master_path : str
            Path to excel file containing the master
            reaction table with a 'reaction' column.

        fingerprints_path : str
            Path to excel file containing per-species
            molecular fingerprints.

        output_path : str
            Path to save the merged dataset.
        """

        self.master_path = master_path
        self.fingerprints_path = fingerprints_path
        self.output_path = output_path

        self.reactant_columns = [
            f'sum_reactant_{col}'
            for col in BOND_COLUMNS
        ]

        self.product_columns = [
            f'sum_product_{col}'
            for col in BOND_COLUMNS
        ]


    @staticmethod
    def parse_side(side_str):
        """
        Extract clean species names from one side of a
        reaction string.

        Removes:
        - surface stars (*)
        - bare star tokens
        - stoichiometric coefficients

        Example:
            2H* -> H
            3CO* -> CO

        Parameters
        ----------
        side_str : str
            One side of reaction string.

        Returns
        -------
        list
            Clean species names.
        """

        species = []

        for part in side_str.split('+'):

            part = part.strip()

            # Ignore bare surface stars: *, 2*, 3*
            if re.fullmatch(r'\d*\*+', part):
                continue


            # Remove trailing adsorption stars
            clean = re.sub(
                r'\*+$',
                '',
                part
            ).strip()


            # Remove stoichiometric prefix
            # Example: 2H -> H
            clean = re.sub(
                r'^\d+',
                '',
                clean
            ).strip()


            if clean:
                species.append(clean)

        return species


    @staticmethod
    def sum_fingerprints(species_list, lookup):
        """
        Sum fingerprint values across species.

        Parameters
        ----------
        species_list : list
            Species names.

        lookup : dict
            Species fingerprint lookup.

        Returns
        -------
        dict
            Summed fingerprint values.
        """

        totals = {
            col: 0
            for col in BOND_COLUMNS
        }


        for sp in species_list:

            if sp in lookup:

                for col in BOND_COLUMNS:

                    val = lookup[sp].get(
                        col,
                        0
                    )

                    totals[col] += (
                        val
                        if val is not None
                        else 0
                    )

            else:

                print(
                    f"⚠ Species '{sp}' not found in fingerprint lookup"
                )


        return totals



    def merge(self):
        """
        Compute reactant and product fingerprint sums
        and merge them into master reaction table.

        Returns
        -------
        pandas.DataFrame
            Dataset with fingerprint features.
        """

        master = pd.read_excel(
            self.master_path
        )


        fp_df = pd.read_excel(
            self.fingerprints_path
        )


        lookup = (
            fp_df
            .set_index('Species')[BOND_COLUMNS]
            .to_dict(orient='index')
        )


        print(
            f"Loaded {len(master)} reactions | "
            f"{len(lookup)} species in fingerprint lookup"
        )


        reactant_rows = []

        product_rows = []


        for idx, row in master.iterrows():

            rxn = row['reaction']


            left, right = rxn.split('→')


            r_species = self.parse_side(left)

            p_species = self.parse_side(right)


            r_fp = self.sum_fingerprints(
                r_species,
                lookup
            )


            p_fp = self.sum_fingerprints(
                p_species,
                lookup
            )


            reactant_rows.append(
                {
                    f'sum_reactant_{col}': val
                    for col, val in r_fp.items()
                }
            )


            product_rows.append(
                {
                    f'sum_product_{col}': val
                    for col, val in p_fp.items()
                }
            )


        r_df = pd.DataFrame(
            reactant_rows
        )


        p_df = pd.DataFrame(
            product_rows
        )


        result = pd.concat(
            [
                master.reset_index(drop=True),
                r_df.reset_index(drop=True),
                p_df.reset_index(drop=True)
            ],
            axis=1
        )


        result = result.rename(
            columns=MASTER_COLUMN_RENAME_MAP
        )


        print(
            "\n===== Sample output "
            "(first 5 rows, fingerprint columns) ====="
        )


        preview = (
            [
                'catalyst',
                'reaction'
            ]
            +
            self.reactant_columns[:6]
            +
            self.product_columns[:6]
        )


        print(
            result[preview]
            .head(5)
            .to_string(index=False)
        )


        if self.output_path.endswith(".csv"):

            result.to_csv(
                self.output_path,
                index=False
            )

        else:

            result.to_excel(
                self.output_path,
                index=False
    )


        print(
            f"\nSaved → {self.output_path} "
            f"({result.shape[0]} rows × {result.shape[1]} cols)"
        )


        print(
            "New columns added: "
            f"{self.reactant_columns + self.product_columns}"
        )


        return result