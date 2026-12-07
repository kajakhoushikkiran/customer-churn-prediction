# Churn Prediction You Can Trust

## Project Overview

This project predicts whether a subscriber is likely to churn using machine learning. It also uses an LLM-based support copilot to classify tickets, extract ticket information, answer policy questions and generate retention recommendations.

## Objectives

- Clean and prepare subscriber data.
- Explore subscriber and recharge datasets.
- Store data in an SQLite database.
- Train and evaluate churn prediction models.
- Tune model parameters and select a prediction threshold.
- Identify important features.
- Generate churn predictions.
- Build a reliable LLM client.
- Classify and extract information from support tickets.
- Retrieve grounded answers from policy documents.
- Generate validated retention briefs.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SQLite
- LangChain
- Pydantic
- Requests
- TF-IDF retrieval

## Project Structure

```text
masai-churn-project/
|
|-- data/
|   |-- raw/
|   |-- clean/
|   |-- policies/
|   |-- churn.db
|
|-- models/
|
|-- outputs/
|   |-- ticket_classification.csv
|   |-- ticket_extraction.csv
|   |-- policy_eval_chunk_80.csv
|   |-- policy_eval_chunk_160.csv
|   |-- policy_eval_chunk_320.csv
|   |-- chunk_size_comparison.csv
|   |-- retention_priority.csv
|   |-- retention_briefs.csv
|
|-- reports/
|
|-- llm_client.py
|-- mock_llm.py
|-- test_llm_client.py
|-- part_d_classifier.py
|-- ticket_extractor.py
|-- policy_qa.py
|-- retention_briefs.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Machine Learning Models

- Dummy Classifier
- Logistic Regression
- Random Forest
- K-Means Clustering
- Linear Regression
- Ridge Regression
- Lasso Regression

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- Validation Cost
- Revenue at Risk

## Part D — Support Copilot

### Task 1: Reliable LLM Client

Implemented `llm_client.py` using the supplied offline `mock_llm.py`.

#### Features

- Builds the required model, messages, temperature and max_tokens payload.
- Adds Authorization and Content-Type headers.
- Supports mock mode and configurable live mode.
- Returns assistant text for HTTP 200.
- Retries HTTP 429 up to 3 times.
- Uses exponential backoff: 0.05, 0.10 and 0.20 seconds.
- Raises an error for other unsuccessful HTTP responses.
- Preserves response text when finish_reason is "length".

#### Demonstration Results

| Test | Result |
|---|---|
| Missing Authorization | HTTP 401 |
| Wrong URL | HTTP 404 |
| max_tokens=3 | finish_reason = length |
| No conversation memory | I do not know your name. |
| Conversation memory | Your name is Asha. |
| 30 simple calls | 3 rate limits recovered, 33 total calls |

All demonstrations matched the supplied mock references.

#### Files

- `llm_client.py`
- `test_llm_client.py`
- `mock_llm.py`

### Task 2: Support Ticket Classification

Implemented three classification prompts using LangChain:

1. Weak zero-shot prompt
2. Strong zero-shot prompt
3. Few-shot prompt

Used `ChatPromptTemplate`, `RunnableLambda` and `StrOutputParser`.

Evaluated the prompts on 146 readable support tickets.

#### Results

| Method | Valid Predictions | Correct Predictions | Accuracy |
|---|---:|---:|---:|
| Weak zero-shot | 0 | 0 | 0.00% |
| Strong zero-shot | 146 | 123 | 84.25% |
| Few-shot | 146 | 142 | 97.26% |

The few-shot prompt improved accuracy by approximately 13.01 percentage points compared with strong zero-shot classification.

#### Output

- `outputs/ticket_classification.csv`

#### File

- `part_d_classifier.py`

### Task 3: Ticket Extraction and Policy Retrieval

#### A. Ticket Extraction

Implemented structured ticket extraction using Pydantic.

Extracted fields:

- Subscriber ID
- Ticket category
- Urgency
- Refund requirement

The extraction system validates JSON responses and retries after validation errors. Tickets that still fail validation are assigned `manual_review` instead of crashing the program.

#### Extraction Results

| Metric | Result |
|---|---:|
| Readable tickets | 146 |
| Successful extractions | 146 |
| Manual review | 0 |
| Total mock calls | 195 |

#### Output

- `outputs/ticket_extraction.csv`

#### File

- `ticket_extractor.py`

#### B. Grounded Policy Retrieval

Implemented policy retrieval using TF-IDF-based similarity search and sentence-based chunking.

The system retrieves relevant policy context and instructs the LLM to answer using only that context.

For questions that cannot be answered from the available policies, the exact fallback response is:

`I don't have enough information to answer that.`

Evaluated using 16 policy questions, including unanswerable questions.

#### Chunk Size Comparison

| Chunk Size | Correct Answers | Total Questions | Accuracy |
|---|---:|---:|---:|
| 80 words | 15 | 16 | 93.75% |
| 160 words | 16 | 16 | 100% |
| 320 words | 16 | 16 | 100% |

The 160-word chunk size was selected because it achieved 100% answer accuracy with a smaller chunk size than 320 words.

The evaluation reported 16/16 retrieval hits for each configuration. The retrieval-hit metric includes the expected fallback cases, so answer accuracy is the main comparison metric.

#### Output Files

- `outputs/policy_eval_chunk_80.csv`
- `outputs/policy_eval_chunk_160.csv`
- `outputs/policy_eval_chunk_320.csv`
- `outputs/chunk_size_comparison.csv`

#### File

- `policy_qa.py`

### Task 4: Retention Brief Generation

Generated retention recommendations for the top 15 subscribers from the Part C revenue-at-risk priority list.

Used subscriber tenure, churn probability and failed recharge history to apply the retention policy.

The selected Random Forest model threshold was 0.25.

#### Retention Policy Rules

| Condition | Recommended Action |
|---|---|
| High risk and 3 or more failed recharges | Auto-renew setup call and 7-day grace extension |
| High risk and tenure of 12 months or more | 15% discount on the next three recharges |
| High risk and tenure below 12 months | Free add-on pack for 2 months |

The failed-recharge rule takes priority over the tenure-based offers.

#### Validation Results

| Metric | Result |
|---|---:|
| Total retention briefs | 15 |
| Pydantic validated | 15 |
| Consistency checks passed | 15 |
| Manual review | 0 |
| High-risk subscribers | 15 |
| Auto-renew recommendations | 3 |
| Loyalty discount recommendations | 5 |
| Free add-on recommendations | 7 |

All 15 generated briefs passed the implemented Pydantic and policy consistency checks.

#### Limitation

The available dataset does not contain historical retention-offer acceptance records. Therefore, the policy's 180-day previous-offer eligibility condition requires separate retention-desk verification. The generated briefs mark this historical check as pending.

#### Output

- `outputs/retention_briefs.csv`

#### File

- `retention_briefs.py`

## Final Project Output

The project combines machine learning-based churn prediction with an LLM-powered support copilot.

It produces:

- Churn prediction results.
- Model evaluation and feature importance reports.
- Customer segmentation.
- Revenue-at-risk analysis.
- Support ticket classifications.
- Structured ticket extractions.
- Grounded policy answers.
- Validated retention recommendations.

## Conclusion

The project demonstrates how machine learning and LLM-based workflows can support telecom customer retention.

The machine learning component identifies subscribers with higher churn risk, while the support copilot helps classify tickets, extract useful information, retrieve policy-based answers and prepare retention recommendations.

All reported results are based on the project's offline mock environment and available datasets.
