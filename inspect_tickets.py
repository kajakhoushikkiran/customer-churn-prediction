
import pandas as pd

df = pd.read_csv("data/raw/tickets.csv")

print("TICKET DATASET")
print("================")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 10 tickets:")
print(df.head(10).to_string(index=False))

print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)
