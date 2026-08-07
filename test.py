import pandas as pd

data = pd.read_csv(r"C:\Users\Asus\Downloads\TransitionStateEnergy\artifacts\processed\final_dataset.csv")

data.info()

data.shape

data.head()

print(list(data.columns))