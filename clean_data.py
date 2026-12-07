import pandas as pd
import os

# Create clean folder
os.makedirs("data/clean", exist_ok=True)

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

print("BEFORE CLEANING")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)

# Remove duplicate records
subscribers = subscribers.drop_duplicates()
recharges = recharges.drop_duplicates()

# Handle missing subscriber values
if "age" in subscribers.columns:
    subscribers["age"] = subscribers["age"].fillna(
        subscribers["age"].median()
    )

if "payment_mode" in subscribers.columns:
    subscribers["payment_mode"] = subscribers["payment_mode"].fillna(
        subscribers["payment_mode"].mode()[0]
    )

if "next_cycle_recharge_inr" in subscribers.columns:
    subscribers["next_cycle_recharge_inr"] = subscribers[
        "next_cycle_recharge_inr"
    ].fillna(
        subscribers["next_cycle_recharge_inr"].median()
    )

# Save cleaned datasets
subscribers.to_csv(
    "data/clean/subscribers_clean.csv", index=False
)

recharges.to_csv(
    "data/clean/recharges_clean.csv", index=False
)

print("\nAFTER CLEANING")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)

print("\nMissing values:")
print(subscribers.isnull().sum())

print("\nDuplicate subscribers:", subscribers.duplicated().sum())
print("Duplicate recharges:", recharges.duplicated().sum())

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")