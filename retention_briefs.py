
import json
import pandas as pd
from pathlib import Path
from typing import Literal
from pydantic import BaseModel
from llm_client import call_llm


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Not High"]
    recommended_action: str
    policy_source: str


# Load project data
priority = pd.read_csv("outputs/retention_priority.csv")
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

# Read selected threshold from Part B summary
summary = Path("outputs/part_b_summary.txt").read_text(
    encoding="utf-8"
)

threshold_line = [
    line for line in summary.splitlines()
    if line.startswith("Selected threshold:")
][0]

threshold = float(threshold_line.split(":")[1].strip())

# Normalize recharge statuses
recharges["status"] = (
    recharges["status"].astype(str).str.lower().str.strip()
)

# Count failed recharges in the available six-month dataset
failed_counts = (
    recharges[recharges["status"] == "failed"]
    .groupby("subscriber_id")
    .size()
    .rename("failed_recharges_6m")
)

# Add subscriber details
data = priority.merge(
    subscribers[
        ["subscriber_id", "tenure_months", "closure_request_logged"]
    ],
    on="subscriber_id",
    how="left"
)

data = data.merge(
    failed_counts,
    on="subscriber_id",
    how="left"
)

data["failed_recharges_6m"] = (
    data["failed_recharges_6m"].fillna(0).astype(int)
)

data["risk_band"] = data["churn_probability"].apply(
    lambda probability: (
        "High" if probability >= threshold else "Not High"
    )
)

# Load exact retention policy
policy = Path(
    "data/policies/retention_offers_policy.txt"
).read_text(encoding="utf-8")

policy_context = (
    "[retention_offers_policy.txt]\n" + policy
)

system_prompt = """
RETENTION BRIEF

You are a telecom retention assistant.
Use only the supplied policy context.
Return only valid JSON with these keys:
subscriber_id, risk_band, recommended_action, policy_source.
Do not invent policy rules.
"""

results = []

for _, row in data.iterrows():

    user_prompt = f"""
subscriber_id: {row['subscriber_id']}
risk_band: {row['risk_band']}
tenure_months: {row['tenure_months']}
failed_recharges_6m: {row['failed_recharges_6m']}

POLICY CONTEXT:
{policy_context}
"""

    raw = call_llm([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ])

    try:
        parsed = json.loads(raw)
        brief = RetentionBrief.model_validate(parsed)

        # Verify subscriber and risk band
        assert brief.subscriber_id == row["subscriber_id"]
        assert brief.risk_band == row["risk_band"]

        # Expected policy action
        if row["risk_band"] == "High":
            if row["failed_recharges_6m"] >= 3:
                expected_action = (
                    "Offer an auto-renew setup call and a "
                    "7 day grace extension."
                )
            elif row["tenure_months"] >= 12:
                expected_action = (
                    "Offer a loyalty discount of 15 percent "
                    "on the next three recharges."
                )
            else:
                expected_action = (
                    "Offer a free add-on pack for 2 months."
                )
        else:
            expected_action = (
                "No retention offer applies; keep monitoring the account."
            )

        assert brief.recommended_action == expected_action
        assert brief.policy_source == "retention_offers_policy.txt"

        status = "validated"

    except Exception as error:
        brief = None
        status = f"manual_review: {error}"

    results.append({
        "subscriber_id": row["subscriber_id"],
        "churn_probability": row["churn_probability"],
        "risk_band": row["risk_band"],
        "tenure_months": row["tenure_months"],
        "failed_recharges_6m": row["failed_recharges_6m"],
        "closure_request_logged": row["closure_request_logged"],
        "recommended_action": (
            brief.recommended_action if brief else ""
        ),
        "policy_source": brief.policy_source if brief else "",
        "validation_status": status,
        "history_check_required": True
    })


# Save all briefs
output = pd.DataFrame(results)
output.to_csv("outputs/retention_briefs.csv", index=False)

print("\nRETENTION BRIEF RESULTS")
print("-----------------------")
print("Total subscribers:", len(output))
print(
    "Validated:",
    (output["validation_status"] == "validated").sum()
)
print(
    "Manual review:",
    (output["validation_status"] != "validated").sum()
)
print("High risk:", (output["risk_band"] == "High").sum())
print(
    "Auto-renew offers:",
    output["recommended_action"].str.contains(
        "auto-renew", case=False, na=False
    ).sum()
)
print("\nSaved: outputs/retention_briefs.csv")

print("\nBRIEF DETAILS")
print(output.to_string(index=False))
