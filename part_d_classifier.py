
import os
import pandas as pd
import part_d.mock_llm as mock_llm

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from llm_client import call_llm


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

tickets = pd.read_csv("data/raw/tickets.csv")
examples = pd.read_csv("data/raw/few_shot_examples.csv")

# Remove unreadable tickets
tickets = tickets[
    tickets["text"].notna()
    & (tickets["text"].str.strip() != "")
    & (tickets["text"].str.strip() != "...")
].copy()

print("Readable tickets:", len(tickets))


# --------------------------------------------------
# 2. CONNECT LANGCHAIN TO MOCK LLM
# --------------------------------------------------

def run_model(prompt_value):
    messages = []

    for message in prompt_value.to_messages():
        role = "user" if message.type == "human" else message.type

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)


llm = RunnableLambda(run_model)

# --------------------------------------------------
# 3. THREE CLASSIFIER PROMPTS
# --------------------------------------------------

weak_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

        You are a customer support ticket classifier.
        Identify the ticket category from:
        billing, signal, plan_change, cancellation.
        Explain your classification in a complete sentence."""
    ),
    ("human", "Ticket: {ticket}")
])

strong_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """TICKET CLASSIFIER

        Classify the customer ticket into exactly one category:
        billing, signal, plan_change, cancellation.

        Return only the label.
        Do not explain your answer.
        Do not include punctuation or additional text."""
    ),
    ("human", "Ticket: {ticket}")
])

# Build few-shot examples in the format understood by mock_llm
example_text = "\n\n".join(
    f"Ticket: {row.text}\nLabel: {row.label}"
    for row in examples.itertuples(index=False)
)

few_shot_system = f"""TICKET CLASSIFIER

Use the following labelled examples to classify customer tickets.

{example_text}

Choose exactly one category:
billing, signal, plan_change, cancellation.

Return only the label. Do not explain your answer."""

few_shot_prompt = ChatPromptTemplate.from_messages([
    ("system", few_shot_system),
    ("human", "Ticket: {ticket}")
])

# Create chains
weak_chain = weak_prompt | llm | StrOutputParser()
strong_chain = strong_prompt | llm | StrOutputParser()
few_shot_chain = few_shot_prompt | llm | StrOutputParser()


# --------------------------------------------------
# 4. RUN CLASSIFIERS
# --------------------------------------------------

def evaluate_chain(chain, method_name):
    mock_llm.reset()

    predictions = []

    for ticket in tickets["text"]:
        try:
            result = chain.invoke({"ticket": ticket})
            predictions.append(result.strip().lower())
        except Exception as error:
            print("Error:", error)
            predictions.append("manual_review")

    actual = tickets["true_category"].str.lower().tolist()

    valid_labels = {
        "billing",
        "signal",
        "plan_change",
        "cancellation"
    }

    valid_count = sum(p in valid_labels for p in predictions)
    correct_count = sum(
        p == a for p, a in zip(predictions, actual)
    )

    rate_calls = mock_llm._state["calls"]

    print("\n", method_name)
    print("------------------------------")
    print("Valid predictions:", valid_count)
    print("Correct predictions:", correct_count)
    print("Accuracy:", round(correct_count / len(actual), 4))
    print("Total mock calls:", rate_calls)

    return predictions


weak_predictions = evaluate_chain(
    weak_chain, "WEAK ZERO-SHOT"
)

strong_predictions = evaluate_chain(
    strong_chain, "STRONG ZERO-SHOT"
)

few_shot_predictions = evaluate_chain(
    few_shot_chain, "FEW-SHOT"
)


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

results = tickets[
    ["ticket_id", "subscriber_id", "text", "true_category"]
].copy()

results["weak_prediction"] = weak_predictions
results["strong_prediction"] = strong_predictions
results["few_shot_prediction"] = few_shot_predictions

os.makedirs("outputs", exist_ok=True)

results.to_csv(
    "outputs/ticket_classification.csv",
    index=False
)

print("\nSaved: outputs/ticket_classification.csv")
print("TASK 2 CLASSIFICATION FINISHED")
