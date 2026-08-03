import os
import sys
import pandas as pd


# Add project root to Python path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.append(PROJECT_ROOT)


from src.features.smiles_generator import SMILESGenerator
from src.features.structural_descriptors import StructuralDescriptorGenerator
from src.features.reaction_features import ReactionFeatureBuilder
from src.features.molecular_fingerprints import MolecularFingerprintGenerator
from src.features.feature_merging import FingerprintFeatureMerger


# ==========================================================
# Paths
# ==========================================================

RAW_DIR = "data/raw"
INTERIM_DIR = "data/interim"
PROCESSED_DIR = "data/processed"


RAW_DATASET = os.path.join(
    RAW_DIR,
    "raw_dataset.xlsx"
)

POSCAR_FILE = os.path.join(
    RAW_DIR,
    "POSCAR"
)


SMILES_FILE = os.path.join(
    INTERIM_DIR,
    "smiles.xlsx"
)

DESCRIPTOR_FILE = os.path.join(
    INTERIM_DIR,
    "structural_descriptors.xlsx"
)

REACTION_FEATURE_FILE = os.path.join(
    INTERIM_DIR,
    "reaction_features.xlsx"
)

FINGERPRINT_FILE = os.path.join(
    INTERIM_DIR,
    "fingerprints.xlsx"
)

FINAL_DATASET = os.path.join(
    PROCESSED_DIR,
    "final_dataset.csv"
)


# ==========================================================
# Create directories
# ==========================================================

def create_directories():

    os.makedirs(
        INTERIM_DIR,
        exist_ok=True
    )

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )


# ==========================================================
# Processing Pipeline
# ==========================================================

def run_processing():

    print("\n==============================")
    print(" STARTING PROCESSING PIPELINE ")
    print("==============================\n")


    create_directories()


    # ------------------------------------------------------
    # Step 1: Generate SMILES
    # ------------------------------------------------------

    print("\n[1/6] Generating SMILES...\n")


    smiles_generator = SMILESGenerator(
        input_path=POSCAR_FILE,
        output_path=SMILES_FILE
    )

    smiles_generator.generate()



    # ------------------------------------------------------
    # Step 2: Generate Structural Descriptors
    # ------------------------------------------------------

    print("\n[2/6] Generating structural descriptors...\n")


    descriptor_generator = StructuralDescriptorGenerator(
        input_path=SMILES_FILE,
        output_path=DESCRIPTOR_FILE
    )

    descriptor_generator.generate()



    # ------------------------------------------------------
    # Step 3: Build Reaction Structural Features
    # ------------------------------------------------------

    print("\n[3/6] Building reaction structural features...\n")


    reaction_builder = ReactionFeatureBuilder(
        master_path=RAW_DATASET,
        descriptors_path=DESCRIPTOR_FILE,
        output_path=REACTION_FEATURE_FILE
    )

    reaction_builder.build()



    # ------------------------------------------------------
    # Step 4: Generate Molecular Fingerprints
    # ------------------------------------------------------

    print("\n[4/6] Generating molecular fingerprints...\n")


    fingerprint_generator = MolecularFingerprintGenerator(
        input_path=SMILES_FILE,
        output_path=FINGERPRINT_FILE
    )

    fingerprint_generator.generate()



    # ------------------------------------------------------
    # Step 5: Merge Fingerprint Features
    # ------------------------------------------------------

    print("\n[5/6] Merging fingerprint features...\n")


    merger = FingerprintFeatureMerger(
        master_path=REACTION_FEATURE_FILE,
        fingerprints_path=FINGERPRINT_FILE,
        output_path=FINAL_DATASET
    )

    final_df = merger.merge()



    # ------------------------------------------------------
    # Step 6: Remove missing target values
    # ------------------------------------------------------

    print("\n[6/6] Cleaning target column...\n")


    final_df = pd.read_excel(
        FINAL_DATASET
    )


    before = len(final_df)


    final_df = final_df.dropna(
        subset=["delta_g"]
    )


    after = len(final_df)


    print(
        f"Removed {before-after} rows "
        "with missing delta_g values."
    )


    final_df.to_csv(
        FINAL_DATASET,
        index=False
    )


    print("\n==============================")
    print(" PROCESSING COMPLETED ")
    print("==============================")

    print(
        f"Final dataset saved at: {FINAL_DATASET}"
    )

    print(
        f"Final shape: {final_df.shape}"
    )



# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    run_processing()