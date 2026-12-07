import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/subscribers.csv")

# Display dataset information
print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Churn Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="churned")
plt.title("Customer Churn Distribution")
plt.xlabel("Churned (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.savefig("churn_distribution.png")
plt.show()

print("Churn visualization completed!")

# 2. Churn by Payment Mode
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="payment_mode", hue="churned")
plt.title("Churn by Payment Mode")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("churn_by_payment.png")
plt.show()

# 3. Churn by Auto Renewal
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="auto_renew", hue="churned")
plt.title("Churn by Auto Renewal")
plt.tight_layout()
plt.savefig("churn_by_autorenew.png")
plt.show()

# 4. Support Calls vs Churn
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="support_calls_90d", hue="churned")
plt.title("Support Calls vs Churn")
plt.tight_layout()
plt.savefig("support_calls_churn.png")
plt.show()

# 5. Customer Viewing Hours vs Churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="churned", y="hours_watched_per_week")
plt.title("Viewing Hours vs Churn")
plt.tight_layout()
plt.savefig("viewing_hours_churn.png")
plt.show()

print("All EDA visualizations completed!")