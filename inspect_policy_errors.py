
import pandas as pd

df = pd.read_csv(
    "reports/policy_evaluation_results.csv"
)

errors = df[
    (df["source_match"] == False) |
    (df["fact_match"] == False)
]

print("INCORRECT POLICY RESULTS")
print("========================")

for _, row in errors.iterrows():
    print("\nQuestion:", row["question"])
    print("Retrieved source:", row["retrieved_source"])
    print("Retrieved answer:", row["retrieved_answer"])
    print("Expected source:", row["expected_source"])
    print("Expected fact:", row["expected_fact"])

print("\nTotal incorrect results:", len(errors))
