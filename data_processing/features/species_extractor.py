import re
import pandas as pd


class SpeciesExtractor:
    """
    Extracts unique chemical species from reaction strings
    and assigns each one a species ID.
    """


    @staticmethod
    def extract_compounds_from_reaction(reaction_string):
        """
        Extract compound names from a single reaction string.

        Removes star tokens (e.g. '3*', '*', '***') and bare
        numeric values, without removing numbers that are part
        of chemical formulas (e.g. 'CH3').

        Parameters
        ----------
        reaction_string : str
            Reaction string.

        Returns
        -------
        list
            Compound names found in the reaction string.
        """

        cleaned_string = re.sub(
            r'\b\d+\*+\b|\*+|-?\d+\.\d+|-?\b\d+\b',
            ' ',
            reaction_string
        )

        # Split by non-alphanumeric characters (spaces, +, ->, etc.)
        # and filter out empty strings

        parts = [
            part.strip()
            for part in re.split(r'[^A-Za-z0-9()]+', cleaned_string)
            if part.strip()
        ]

        compounds = []

        for part in parts:
            compounds.append(part)

        return compounds


    def extract(self, df, reaction_column='reaction'):
        """
        Extract all unique species from a reaction dataset
        and assign each one a species ID.

        Parameters
        ----------
        df : pandas.DataFrame
            Dataset containing a reaction column.

        reaction_column : str
            Name of the column containing reaction strings.

        Returns
        -------
        pandas.DataFrame
            Table with 'Compound' and 'Species ID' columns.
        """

        all_unique_compounds = set()

        for reaction in df[reaction_column].astype(str).unique():

            compounds_in_reaction = self.extract_compounds_from_reaction(
                reaction
            )

            all_unique_compounds.update(compounds_in_reaction)

        sorted_compounds = sorted(list(all_unique_compounds))

        compound_to_id = {
            compound: f'C{i + 1}'
            for i, compound in enumerate(sorted_compounds)
        }

        species_data = []

        for compound in sorted_compounds:

            species_id = compound_to_id[compound]

            species_data.append({
                'Compound': compound,
                'Species ID': species_id
            })

        species_df = pd.DataFrame(species_data)

        print(f"Found {len(species_df)} unique species.")

        return species_df