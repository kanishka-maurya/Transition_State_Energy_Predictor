import re
import pandas as pd

from src.constants.constants import (
    STRUCTURAL_DESCRIPTOR_COLUMNS,
    MASTER_COLUMN_RENAME_MAP
)


class ReactionFeatureBuilder:
    """
    Builds reaction-level structural features.

    For every reaction, sums the structural descriptors
    of the species present on the reactant side and merges
    them into the master reaction table.
    """

    def __init__(
        self,
        master_path,
        descriptors_path,
        output_path
    ):
        """
        Initialize reaction feature builder.

        Parameters
        ----------
        master_path : str
            Path to excel file containing the master
            reaction table with a 'reaction' column.

        descriptors_path : str
            Path to excel file containing per-species
            structural descriptors.

        output_path : str
            Path where reaction features will be saved.
        """

        self.master_path = master_path
        self.descriptors_path = descriptors_path
        self.output_path = output_path


    @staticmethod
    def parse_reactant_side(rxn_str):
        """
        Extract species names and star count from the
        reactant side of a reaction string.

        Parameters
        ----------
        rxn_str : str
            Reaction string.

        Returns
        -------
        tuple
            species_list : list of clean species names
            total_stars  : total number of surface stars
        """

        left = rxn_str.split('→')[0].strip()

        parts = [
            part.strip()
            for part in left.split('+')
        ]

        species_list = []

        total_stars = 0

        for part in parts:

            # Bare star token: *, 2*, 3*, etc.
            if re.fullmatch(r'\d*\*+', part):

                total_stars += part.count('*')

            else:

                # Count stars attached to species
                total_stars += part.count('*')

                # Remove trailing stars
                clean = re.sub(r'\*+$', '', part).strip()

                if clean:
                    species_list.append(clean)

        return species_list, total_stars


    def build(self):
        """
        Compute reactant-side structural features for every
        reaction and merge them into the master table.

        Returns
        -------
        pandas.DataFrame
            Master table with structural features added.
        """

        master = pd.read_excel(self.master_path)

        desc_df = pd.read_excel(self.descriptors_path)

        desc = desc_df.set_index('Species').to_dict(
            orient='index'
        )

        print(f"Master reactions : {len(master)}")
        print(f"Species in lookup: {len(desc)}")


        rows = []

        missing_log = []


        for idx, row in master.iterrows():

            rxn = row['reaction']

            sp_list, n_stars = self.parse_reactant_side(rxn)


            totals = {
                col: 0.0
                for col in STRUCTURAL_DESCRIPTOR_COLUMNS
            }


            row_missing = []


            for sp in sp_list:

                if sp in desc:

                    d = desc[sp]

                    for col in STRUCTURAL_DESCRIPTOR_COLUMNS:

                        val = d.get(col, 0)

                        if pd.notna(val):
                            totals[col] += val

                else:

                    row_missing.append(sp)


            if row_missing:

                missing_log.append(
                    (idx, rxn, row_missing)
                )


            out = {

                'total_stars': n_stars,

                't_n_c': int(totals['t_n_c']),

                't_n_h': int(totals['t_n_h']),

                't_n_o': int(totals['t_n_o']),

                'sum_mw': round(totals['mw'], 4),

                'sum_logp': round(totals['logp'], 4),

                'sum_balaban': round(totals['balaban'], 4),

                'sum_hall': round(totals['hall'], 4),

            }


            rows.append(out)



        feat_df = pd.DataFrame(rows)


        # Merge features with master reaction table

        result = pd.concat(
            [
                master.reset_index(drop=True),
                feat_df
            ],
            axis=1
        )


        result = result.rename(
            columns=MASTER_COLUMN_RENAME_MAP
        )


        preview_cols = [
            'catalyst',
            'reaction',
            'direction',
            'bond_type',
            'total_stars',
            't_n_c',
            't_n_h',
            't_n_o',
            'sum_mw',
            'sum_logp',
            'sum_balaban',
            'sum_hall'
        ]


        print(
            result[preview_cols]
            .head(10)
            .to_string(index=False)
        )


        # Save reaction features
        result.to_excel(
            self.output_path,
            index=False
        )


        print(
            f"Saved reaction features to: {self.output_path}"
        )


        # Report missing species
        if missing_log:

            print(
                f"\n⚠ Missing species found in "
                f"{len(missing_log)} reactions"
            )

            for item in missing_log[:5]:

                print(item)


        return result