import os
import re
import subprocess
import tempfile
from collections import Counter

import openpyxl
import pandas as pd
from rdkit import Chem


class SMILESGenerator:
    """
    Generates SMILES strings for adsorbed species from VASP
    POSCAR structure files.

    Parses a concatenated multi-block POSCAR file, strips the
    surface (catalyst) atoms, converts the remaining molecular
    fragment to XYZ coordinates and generates a canonical SMILES
    string for it using Open Babel.
    """


    def __init__(
        self,
        input_path,
        output_path,
        surface_element="Cu"
    ):
        """
        Initialize SMILES generator.

        Parameters
        ----------
        input_path : str
            Path to concatenated multi-block POSCAR file.

        output_path : str
            Path to save the generated SMILES table.

        surface_element : str
            Element symbol of the catalyst surface to exclude
            when building the molecular fragment.
        """

        self.input_path = input_path

        self.output_path = output_path

        self.surface_element = surface_element


    @staticmethod
    def parse_poscar_blocks(filepath):
        """
        Parse a concatenated multi-block POSCAR file.

        Parameters
        ----------
        filepath : str
            Path to the POSCAR file.

        Returns
        -------
        list
            List of dicts, one per species block.
        """

        with open(filepath, "r") as f:
            lines = f.readlines()

        blocks = []

        i = 0

        while i < len(lines):

            line = lines[i].strip()

            if not line or line.startswith("#"):
                i += 1
                continue

            # Heuristic: a new block starts with a species name
            # (letters/digits, no spaces at start, not a coordinate line)

            if re.match(r'^[A-Za-z][A-Za-z0-9_\-]*\s*$', line):

                species_name = line.strip()

                i += 1

                # Line 2: scale factor

                if i >= len(lines): break

                scale = float(lines[i].strip())

                i += 1

                # Lines 3-5: lattice vectors

                lattice = []

                for _ in range(3):

                    if i >= len(lines): break

                    lattice.append(
                        [val * scale for val in map(float, lines[i].split())]
                    )

                    i += 1

                # Line 6: element symbols

                if i >= len(lines): break

                elem_syms = lines[i].split()

                i += 1

                # Line 7: counts per element

                if i >= len(lines): break

                elem_counts = list(map(int, lines[i].split()))

                i += 1

                # Optional "Selective dynamics" line

                if i >= len(lines): break

                if lines[i].strip().lower().startswith("selective"):
                    i += 1  # skip

                # Coordinate type: Direct or Cartesian

                if i >= len(lines): break

                coord_type = lines[i].strip().lower()

                i += 1

                # Read all atom coordinates

                total_atoms = sum(elem_counts)

                atoms = []

                elem_index = 0

                atom_in_elem = 0

                for _ in range(total_atoms):

                    if i >= len(lines): break

                    parts = lines[i].split()

                    if len(parts) < 3:
                        i += 1
                        continue

                    coords = list(map(float, parts[:3]))

                    # Determine element for this atom

                    while (
                        elem_index < len(elem_counts)
                        and atom_in_elem >= elem_counts[elem_index]
                    ):
                        elem_index += 1
                        atom_in_elem = 0

                    elem = (
                        elem_syms[elem_index]
                        if elem_index < len(elem_syms)
                        else "X"
                    )

                    atoms.append({"elem": elem, "frac": coords})

                    atom_in_elem += 1

                    i += 1

                blocks.append({
                    "name": species_name,
                    "lattice": lattice,
                    "atoms": atoms,
                    "coord_type": coord_type,
                })

            else:
                i += 1

        return blocks


    @staticmethod
    def frac_to_cart(frac, lattice):
        """
        Convert fractional coordinates to Cartesian (Angstrom).

        Parameters
        ----------
        frac : list
            Fractional coordinates [a, b, c].

        lattice : list
            3x3 lattice vector matrix.

        Returns
        -------
        list
            Cartesian coordinates [x, y, z].
        """

        cart = [0.0, 0.0, 0.0]

        for i in range(3):
            for j in range(3):
                cart[i] += frac[j] * lattice[j][i]

        return cart


    def write_xyz(self, atoms, lattice, coord_type):
        """
        Write a temporary XYZ file containing only the
        non-surface atoms.

        Parameters
        ----------
        atoms : list
            List of atom dicts with 'elem' and 'frac' keys.

        lattice : list
            3x3 lattice vector matrix.

        coord_type : str
            'Direct'/'Cartesian' coordinate type string.

        Returns
        -------
        tuple
            (xyz_path, kept) where xyz_path is the temporary
            file path (or None) and kept is the list of
            (element, cartesian) tuples written.
        """

        kept = []

        for atom in atoms:

            if atom["elem"] == self.surface_element:
                continue

            if coord_type.startswith("d"):  # Direct / fractional
                cart = self.frac_to_cart(atom["frac"], lattice)
            else:  # Cartesian
                cart = [c * 1.0 for c in atom["frac"]]  # scale already applied

            kept.append((atom["elem"], cart))

        if not kept:
            return None, []

        tmp = tempfile.NamedTemporaryFile(
            suffix=".xyz",
            delete=False,
            mode="w"
        )

        tmp.write(f"{len(kept)}\n")

        tmp.write("generated by smiles_generator.py\n")

        for elem, (x, y, z) in kept:
            tmp.write(f"{elem:4s}  {x:14.8f}  {y:14.8f}  {z:14.8f}\n")

        tmp.close()

        return tmp.name, kept


    @staticmethod
    def xyz_to_smiles(xyz_path):
        """
        Convert an XYZ file to a canonical SMILES string
        using the Open Babel CLI.

        Parameters
        ----------
        xyz_path : str
            Path to the XYZ file.

        Returns
        -------
        str
            Canonical SMILES string, or an "ERROR: ..." message
            if conversion failed.
        """

        try:

            result = subprocess.run(
                ["obabel", xyz_path, "-ixyz", "-osmi", "--canonical"],
                capture_output=True,
                text=True,
                timeout=30
            )

            out = result.stdout.strip()

            if out:
                smiles = out.split()[0]
                return smiles

            return f"ERROR: {result.stderr.strip()}"

        except FileNotFoundError:
            return "ERROR: obabel not found \u2014 install openbabel"

        except subprocess.TimeoutExpired:
            return "ERROR: timeout"


    def generate(self):
        """
        Generate SMILES strings for every species block in the
        POSCAR file and save the result.

        Returns
        -------
        pandas.DataFrame
            Table of generated SMILES with columns
            'Species', 'Mol Formula', 'SMILES'.
        """

        blocks = self.parse_poscar_blocks(self.input_path)

        print(f"{len(blocks)} species blocks are found from the file.\n")

        results = []

        for blk in blocks:

            name = blk["name"]

            # Write molecular XYZ (surface element stripped)

            xyz_path, kept = self.write_xyz(
                blk["atoms"],
                blk["lattice"],
                blk["coord_type"]
            )

            if xyz_path is None or not kept:

                smiles = "ERROR: no non-surface atoms found"

                mol_formula = ""

            else:

                # Build formula from kept atoms for verification

                cnt = Counter(atom[0] for atom in kept)

                mol_formula = "".join(
                    f"{elem}{cnt[elem]}"
                    for elem in sorted(cnt)
                )

                # Generate SMILES

                smiles = self.xyz_to_smiles(xyz_path)

                os.unlink(xyz_path)  # clean up temp file

            print(
                f"  {name:25s}  atoms={mol_formula:12s}  SMILES={smiles}"
            )

            results.append({
                "Species": name,
                "Mol Formula": mol_formula,
                "SMILES": smiles,
            })

        out = pd.DataFrame(results)

        self._save(results)

        return out


    def _save(self, results):
        """
        Save generated SMILES results to an excel file.

        Parameters
        ----------
        results : list
            List of dicts with 'Species', 'Mol Formula', 'SMILES'.
        """

        wb = openpyxl.Workbook()

        ws = wb.active

        ws.title = "VASP SMILES"

        headers = ["Species", "Mol Formula", "SMILES"]

        ws.append(headers)

        for r in results:
            ws.append([r["Species"], r["Mol Formula"], r["SMILES"]])

        for col in ws.columns:

            max_len = max(
                len(str(cell.value or ""))
                for cell in col
            )

            ws.column_dimensions[col[0].column_letter].width = min(
                max_len + 4,
                70
            )

        wb.save(self.output_path)


    @staticmethod
    def visualize(smiles):
        """
        Parse and display the molecular structure for a
        SMILES string, for sanity-checking generated SMILES.

        Only works in a Jupyter/IPython environment.

        Parameters
        ----------
        smiles : str
            SMILES string to visualize.
        """

        try:

            from rdkit.Chem.Draw import IPythonConsole  # noqa: F401
            from IPython.display import display

            mol = Chem.MolFromSmiles(smiles)

            if mol is not None:
                print(f"Displaying molecule for SMILES: {smiles}")
                display(mol)
            else:
                print(f"Could not parse SMILES: {smiles}")

        except Exception as e:
            print(f"Error processing SMILES '{smiles}': {e}")