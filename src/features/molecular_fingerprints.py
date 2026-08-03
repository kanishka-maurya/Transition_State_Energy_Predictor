import pandas as pd
from rdkit import Chem
from src.constants.constants import BOND_COLUMNS


class MolecularFingerprintGenerator:
    """
    Generates per-species molecular fingerprints.

    Computes a 17-feature bond-level fingerprint capturing
    atom types (C0-C3, O0-O1) and bond counts (C-H, C-O,
    C=O, O-H, C-C) using RDKit.
    """


    def __init__(
        self,
        input_path,
        output_path
    ):
        """
        Initialize fingerprint generator.

        Parameters
        ----------
        input_path : str
            Path to excel file containing
            'Species', 'Mol Formula' and 'SMILES' columns.

        output_path : str
            Path to save the computed fingerprint table.
        """

        self.input_path = input_path

        self.output_path = output_path


    @staticmethod
    def get_atom_type(atom):
        """
        Return atom type label based on free valence.

        Parameters
        ----------
        atom : rdkit.Chem.Atom
            RDKit atom object.

        Returns
        -------
        str or None
            Atom type label ('C0'-'C3' or 'O0'/'O1').
            None for atoms other than C and O.
        """

        sym = atom.GetSymbol()

        if sym not in ('C', 'O'):
            return None

        h = (
            atom.GetNumExplicitHs()
            + atom.GetNumImplicitHs()
        )

        bo_sum = sum(
            bond.GetBondTypeAsDouble()
            for bond in atom.GetBonds()
        )

        normal_val = {'C': 4, 'O': 2}[sym]

        free_val = round(normal_val - bo_sum - h)

        return f'{sym}{free_val}'


    def compute_fingerprint(self, smiles):
        """
        Compute the 17-feature fingerprint for a SMILES string.

        Parameters
        ----------
        smiles : str
            SMILES representation of a species.

        Returns
        -------
        dict or None
            Fingerprint dictionary keyed by BOND_COLUMNS.
            None if the SMILES string could not be parsed.
        """

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None

        fp = {key: 0 for key in BOND_COLUMNS}

        atom_types = {}

        # Atom counts and X-H bond counts

        for atom in mol.GetAtoms():

            t = self.get_atom_type(atom)

            sym = atom.GetSymbol()

            h = (
                atom.GetNumExplicitHs()
                + atom.GetNumImplicitHs()
            )

            if t is not None:
                atom_types[atom.GetIdx()] = t
                fp[t] += 1

            if sym == 'C' and h > 0:
                fp['C-H'] += h

            if sym == 'O' and h > 0:
                fp['O-H'] += h

        # Heavy-atom bond counts

        for bond in mol.GetBonds():

            i = bond.GetBeginAtomIdx()

            j = bond.GetEndAtomIdx()

            ti = atom_types.get(i)

            tj = atom_types.get(j)

            bo = bond.GetBondTypeAsDouble()

            if ti is None or tj is None:
                continue

            si, sj = ti[0], tj[0]

            # C-O and C=O

            if {si, sj} == {'C', 'O'}:

                o_type = ti if si == 'O' else tj

                if bo == 2.0:
                    fp['C=O'] += 1
                elif bo == 1.0:
                    fp[f'C-{o_type}'] += 1

            # C-C: each bond counted as 1 regardless of bond order

            elif si == 'C' and sj == 'C':

                n1, n2 = int(ti[1]), int(tj[1])

                key = f'C{min(n1, n2)}-C{max(n1, n2)}'

                if key in fp:
                    fp[key] += 1

        return fp


    def generate(self):
        """
        Compute fingerprints for every species and save the result.

        Returns
        -------
        pandas.DataFrame
            Table of computed molecular fingerprints.
        """

        df = pd.read_excel(self.input_path)

        print(f"Loaded {len(df)} species from '{self.input_path}'")

        records = []

        failed = []

        for _, row in df.iterrows():

            species = row['Species']

            smiles = str(row['SMILES'])

            fp = self.compute_fingerprint(smiles)

            if fp is None:
                print(f"  \u26a0 Invalid SMILES for {species}: '{smiles}'")
                failed.append(species)
                fp = {key: None for key in BOND_COLUMNS}

            records.append({
                'Species': species,
                'Mol Formula': row['Mol Formula'],
                'SMILES': smiles,
                **fp
            })

        out = pd.DataFrame(records)

        out.to_excel(self.output_path, index=False)

        return out