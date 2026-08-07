from data_processing.load_data import DataLoader
from src.config.experiment_config import (
    DATA_CONFIG,
    MODEL_CONFIG,
    RESULT_CONFIG
)
from experiments.baseline import BaselineExperiment

# Load dataset
data = DataLoader.load(
    DATA_CONFIG["dataset_path"]
)

# Baseline features
feature_columns = [
  'delta_g_rxn', 'IP', 'allen_en', 'pauling_electronegativity',
   'work_function', 'd_band_center', 'd_bandwidth', 'd_band_filling', 'cohesive', 'lat_cons',
     'total_stars', 't_n_c', 't_n_h', 't_n_o', 'sum_mw', 'sum_logp', 'sum_balaban', 'sum_hall',
       'sum_reactant_O0', 'sum_reactant_O1', 'sum_reactant_C0', 'sum_reactant_C1', 'sum_reactant_C2', 
       'sum_reactant_C3', 'sum_reactant_C-H', 'sum_reactant_C-O0', 'sum_reactant_C-O1', 'sum_reactant_C=O',
         'sum_reactant_O-H', 'sum_reactant_C0-C0', 'sum_reactant_C0-C1', 'sum_reactant_C0-C2', 'sum_reactant_C0-C3', 
         'sum_reactant_C1-C1', 'sum_reactant_C1-C2', 'sum_product_O0', 'sum_product_O1', 'sum_product_C0',
           'sum_product_C1', 'sum_product_C2', 'sum_product_C3', 'sum_product_C-H', 'sum_product_C-O0',
             'sum_product_C-O1', 'sum_product_C=O', 'sum_product_O-H', 'sum_product_C0-C0', 'sum_product_C0-C1',
               'sum_product_C0-C2', 'sum_product_C0-C3', 'sum_product_C1-C1', 'sum_product_C1-C2'
]

experiment = BaselineExperiment(
    data=data,
    feature_columns=feature_columns,
    target_column="delta_g",
    catalyst_column="catalyst",
    models=MODEL_CONFIG["models"],
    result_dir=RESULT_CONFIG["result_directory"]
)

comparison = experiment.run()

print(comparison)