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
            Reaction string, e.g. "A + B* -> C".

        Returns
        -------
        tuple
            species_list : list of clean species names (stars stripped)
            total_stars  : total star count on the reactant side
                           (species stars + bare stars)
        """

        left = rxn_str.split('\u2192')[0].strip()

        parts = [
            part.strip()
            for part in left.split('+')
        ]

        species_list = []

        total_stars = 0

        for part in parts:

            # bare star token: '*', '2*', '3*' etc.

            if re.fullmatch(r'\d*\*+', part):
                total_stars += part.count('*')

            else:

                # count stars attached to species name

                total_stars += part.count('*')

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
            Master table with reactant-side structural
            feature columns added.
        """

        master = pd.read_excel(self.master_path)

        desc_df = pd.read_excel(self.descriptors_path)

        desc = desc_df.set_index('Species').to_dict(orient='index')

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
                        totals[col] += val if pd.notna(val) else 0

                else:
                    row_missing.append(sp)

            if row_missing:
                missing_log.append((idx, rxn, row_missing))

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

        # Merge with master dataset

        result = pd.concat(
            [master.reset_index(drop=True), feat_df],
            axis=1
        )

        result = result.rename(columns=MASTER_COLUMN_RENAME_MAP)

        preview_cols = [
            'Catalyst', 'Reaction', 'Direction', 'bond_type',
            'total_stars', 't_n_c', 't_n_h', 't_n_o',
            'sum_mw', 'sum_logp', 'sum_balaban', 'sum_hall'
        ]

        print(result[preview_cols].head(10).to_string(index=False))

        return result