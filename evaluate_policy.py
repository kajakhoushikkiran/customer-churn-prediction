
import pandas as pd
from part_d.policy_qa import find_policy_answer

# Load evaluation questions
df = pd.read_csv("data/raw/policy_eval.csv")

results = []

for _, row in df.iterrows():
    question = row["question"]

    # Use the updated policy QA system
    answer = find_policy_answer(question)

    # Extract answer and source
    answer_text = answer
    source = ""

    for line in answer.splitlines():
        if line.startswith("Answer:"):
            answer_text = line.replace("Answer:", "").strip()

        elif line.startswith("Source:"):
            source = line.replace("Source:", "").strip()

    expected_source = row["expected_file"]
    expected_fact = row["expected_fact"]

    source_match = (
        source == expected_source
        if pd.notna(expected_source) else None
    )

    fact_match = (
        str(expected_fact).lower() in answer_text.lower()
        if pd.notna(expected_fact) else None
    )

    results.append({
        "question": question,
        "retrieved_source": source,
        "retrieved_answer": answer_text,
        "expected_source": expected_source,
        "expected_fact": expected_fact,
        "source_match": source_match,
        "fact_match": fact_match
    })


results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/policy_evaluation_results.csv",
    index=False
)

labeled = results_df[
    results_df["expected_source"].notna()
    & results_df["expected_fact"].notna()
]

print("\nUPDATED POLICY EVALUATION RESULTS")
print("=================================")

print("Total questions:", len(results_df))

if len(labeled) > 0:
    print(
        "Source accuracy:",
        round(labeled["source_match"].mean() * 100, 2), "%"
    )

    print(
        "Exact fact match rate:",
        round(labeled["fact_match"].mean() * 100, 2), "%"
    )

print("\nIndividual Results:")

for _, row in results_df.iterrows():
    print("\nQuestion:", row["question"])
    print("Retrieved source:", row["retrieved_source"])
    print("Retrieved answer:", row["retrieved_answer"])
    print("Source match:", row["source_match"])
    print("Fact match:", row["fact_match"])

print("\nSaved: reports/policy_evaluation_results.csv")
