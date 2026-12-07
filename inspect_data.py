import pandas as pd

subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

print("\n===== SUBSCRIBERS =====")
print("Shape:", subscribers.shape)
print("Columns:", subscribers.columns.tolist())
print("Missing values:\n", subscribers.isnull().sum())
print("Duplicate rows:", subscribers.duplicated().sum())

print("\n===== RECHARGES =====")
print("Shape:", recharges.shape)
print("Columns:", recharges.columns.tolist())
print("Missing values:\n", recharges.isnull().sum())
print("Duplicate rows:", recharges.duplicated().sum())
print("\n===== MISSING SUBSCRIBER COLUMNS =====")
print(subscribers.isnull().sum()[subscribers.isnull().sum() > 0])