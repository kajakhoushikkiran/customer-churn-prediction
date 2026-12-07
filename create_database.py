
import sqlite3
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

# Connect to SQLite database
conn = sqlite3.connect("data/churn.db")

# Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

# Store datasets as SQL tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)

print("Database created successfully!")

# Verify tables
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
print("Tables:", cursor.fetchall())

conn.close()
