import re
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, GraphDescriptors, rdMolDescriptors


class StructuralDescriptorGenerator:
    """
    Generates per-species structural descriptors.

    Computes:
    - Atom counts (C, H, O) from the molecular formula
    - Molecular weight, LogP, Balaban index and
      Hall-Kier alpha from the SMILES string
    """


    def __init__(
        self,
        input_path,
        output_path
    ):
        """
        Initialize descriptor generator.

        Parameters
        ----------
        input_path : str
            Path to excel file containing
            'Species', 'Mol Formula' and 'SMILES' columns.

        output_path : str
            Path to save the computed descriptor table.
        """

        self.input_path = input_path

        self.output_path = output_path


    @staticmethod
    def parse_atom_counts(formula):
        """
        Extract C, H and O atom counts from a molecular formula.

        Parameters
        ----------
        formula : str
            Molecular formula string, e.g. "C3H6O2".

        Returns
        -------
        tuple
            (n_carbon, n_hydrogen, n_oxygen)
        """

        def _count(symbol):

            match = re.search(
                rf'{symbol}(\d+)',
                formula
            )

            if match:
                return int(match.group(1))

            # Symbol present but no digit -> count = 1

            return 1 if re.search(
                rf'(?<![A-Z]){symbol}(?!\d)',
                formula
            ) or symbol in formula else 0

        return (
            _count('C'),
            _count('H'),
            _count('O')
        )


    @staticmethod
    def compute_rdkit_descriptors(smiles):
        """
        Compute RDKit descriptors for a given SMILES string.

        Gives molecular weight, LogP, Balaban index
        and Hall-Kier alpha.

        Parameters
        ----------
        smiles : str
            SMILES representation of a species.

        Returns
        -------
        tuple
            (mw, logp, balaban, hall_kier)

            Returns (None, None, None, None) if the
            SMILES string could not be parsed.
        """

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None, None, None, None

        mol_h = Chem.AddHs(mol)  # adds explicit H for MW

        mw = round(
            Descriptors.MolWt(mol_h),
            4
        )

        logp = round(
            Descriptors.MolLogP(mol),
            4
        )

        balaban = round(
            GraphDescriptors.BalabanJ(mol),
            4
        )

        hall_kier = round(
            rdMolDescriptors.CalcHallKierAlpha(mol),
            4
        )

        return mw, logp, balaban, hall_kier


    def generate(self):
        """
        Compute descriptors for every species and save the result.

        Returns
        -------
        pandas.DataFrame
            Table of computed structural descriptors.
        """

        df = pd.read_excel(self.input_path)

        print(f"Loaded {len(df)} species.")

        records = []

        failed = []

        for _, row in df.iterrows():

            species = row['Species']

            formula = str(row['Mol Formula'])

            smiles = str(row['SMILES'])

            # Atom counts from formula

            n_c, n_h, n_o = self.parse_atom_counts(formula)

            # RDKit descriptors from SMILES

            mw, logp, balaban, hall = self.compute_rdkit_descriptors(
                smiles
            )

            if mw is None:
                print(
                    f"  \u26a0 Could not parse SMILES for "
                    f"{species}: '{smiles}'"
                )
                failed.append(species)

            records.append({
                'Species': species,
                'Mol Formula': formula,
                'SMILES': smiles,
                't_n_c': n_c,
                't_n_h': n_h,
                't_n_o': n_o,
                'mw': mw,
                'logp': logp,
                'balaban': balaban,
                'hall': hall,
            })

        out = pd.DataFrame(records)

        print("\n===== Descriptor Table =====")
        print(out.to_string(index=False))

        if failed:
            print(f"\n\u26a0 Failed to compute descriptors for: {failed}")

        out.to_excel(self.output_path)

        return out