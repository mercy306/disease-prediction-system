import pandas as pd

data = pd.read_csv("dataset/Testing.csv")

print(data.head())
print("\nDataset shape:")
print(data.shape)

print("\nDuplicate rows:")
print(data.duplicated().sum())