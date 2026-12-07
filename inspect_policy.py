
import pandas as pd

file_path = "data/raw/policy_eval.csv"

df = pd.read_csv(file_path)

print("POLICY EVALUATION DATA")
print("======================")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 10 Rows:")
print(df.head(10).to_string(index=False))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)
