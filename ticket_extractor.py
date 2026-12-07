
import json
import pandas as pd

from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from llm_client import call_llm
import part_d.mock_llm as mock_llm


class TicketExtraction(BaseModel):
    subscriber_id: Optional[str] = None

    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    ]

    urgency: int = Field(ge=1, le=5)

    wants_refund: bool


SYSTEM_PROMPT = """
TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Return ONLY valid JSON with these fields:
subscriber_id, category, urgency, wants_refund.

Allowed categories:
billing, signal, plan_change, cancellation.

Urgency must be an integer from 1 to 5.
subscriber_id must be a string or null.
wants_refund must be true or false.

Do not include explanations or Markdown.
"""


def extract_ticket(ticket):

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ticket}
    ]

    for attempt in range(2):

        response = call_llm(messages)

        try:
            data = json.loads(response)
            record = TicketExtraction.model_validate(data)

            return record.model_dump(), "success", attempt + 1

        except (json.JSONDecodeError, ValidationError) as error:

            messages.append({
                "role": "user",
                "content": (
                    "VALIDATION ERROR: "
                    + str(error)
                    + ". Return corrected valid JSON only."
                )
            })

    return None, "manual_review", 2


def main():

    tickets = pd.read_csv("data/raw/tickets.csv")

    tickets = tickets[
        tickets["text"].notna()
        & (tickets["text"].str.strip() != "")
        & (tickets["text"].str.strip() != "...")
    ].copy()

    mock_llm.reset()

    results = []

    for row in tickets.itertuples(index=False):

        record, status, attempts = extract_ticket(row.text)

        if record is None:
            record = {
                "subscriber_id": None,
                "category": None,
                "urgency": None,
                "wants_refund": None
            }

        results.append({
            "ticket_id": row.ticket_id,
            "original_text": row.text,
            **record,
            "status": status,
            "attempts": attempts
        })

    output = pd.DataFrame(results)

    output.to_csv(
        "outputs/ticket_extraction.csv",
        index=False
    )

    print("TICKET EXTRACTION RESULTS")
    print("-------------------------")
    print("Readable tickets:", len(output))
    print("Successful:", (output["status"] == "success").sum())
    print("Manual review:", (output["status"] == "manual_review").sum())
    print("Total mock calls:", mock_llm._state["calls"])

    print("\nCategory distribution:")
    print(output["category"].value_counts(dropna=False))

    print("\nSaved: outputs/ticket_extraction.csv")


if __name__ == "__main__":
    main()
