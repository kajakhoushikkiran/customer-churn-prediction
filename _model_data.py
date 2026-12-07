
import pandas as pd
from sklearn.model_selection import train_test_split

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers_clean.csv")

# Remove duplicate rows
df = df.drop_duplicates()

# Define target variable
y = df["churned"]

# Remove ID and leakage columns
X = df.drop(
    columns=[
        "subscriber_id",
        "churned",
        "closure_request_logged",
        "next_cycle_recharge_inr"
    ],
    errors="ignore"
)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save datasets
X_train.to_csv("data/clean/X_train.csv", index=False)
X_test.to_csv("data/clean/X_test.csv", index=False)
y_train.to_csv("data/clean/y_train.csv", index=False)
y_test.to_csv("data/clean/y_test.csv", index=False)

print("DATA SPLIT COMPLETED!")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

print("\nChurn distribution:")
print(y.value_counts())
