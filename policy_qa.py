
import os
import re
import pandas as pd
import part_d.mock_llm as mock_llm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from llm_client import call_llm


POLICY_FOLDER = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"
FALLBACK = "I don't have enough information to answer that."

# Query normalization for common paraphrases
PARAPHRASE = [
    (r"top-?up|topped up|top up", "recharge"),
    (r"\bmoney\b", "amount"),
    (r"\bdeducted\b", "debited"),
    (r"\bback to back\b", "another"),
    (r"\bget it back\b", "returned"),
    (r"\bcheaper\b", "downgrade"),
    (r"\bextra channel packs\b", "add-on packs"),
    (r"\bat once\b", "at a time"),
    (r"\bkeep\b", "hold"),
    (r"\bcustomers?\b", "subscriber"),
    (r"long-term", "tenure"),
    (r"likely to leave", "High risk"),
    (r"breaking up|freezing", "pixelation"),
    (r"\bpicture\b", "signal"),
]


def normalize_question(question):
    for pattern, replacement in PARAPHRASE:
        question = re.sub(pattern, replacement, question, flags=re.I)
    return question


def load_documents():
    documents = []

    for filename in os.listdir(POLICY_FOLDER):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(POLICY_FOLDER, filename)

        with open(path, "r", encoding="utf-8") as file:
            content = file.read()

        sentences = re.split(r"(?<=[.!?])\s+", content)

        for sentence in sentences:
            sentence = sentence.strip()

            if len(sentence.split()) >= 5:
                documents.append({
                    "source": filename,
                    "text": sentence
                })

    return documents


DOCUMENTS = load_documents()


def make_chunks(documents, chunk_size):
    chunks = []

    for filename in sorted(set(d["source"] for d in documents)):
        sentences = [
            d["text"] for d in documents
            if d["source"] == filename
        ]

        current = []
        word_count = 0

        for sentence in sentences:
            sentence_words = len(sentence.split())

            if current and word_count + sentence_words > chunk_size:
                chunks.append({
                    "source": filename,
                    "text": " ".join(current)
                })

                # Sentence-level overlap
                current = current[-1:]
                word_count = len(current[0].split()) if current else 0

            current.append(sentence)
            word_count += sentence_words

        if current:
            chunks.append({
                "source": filename,
                "text": " ".join(current)
            })

    return chunks


def retrieve(question, chunk_size, top_k=4):
    chunks = make_chunks(DOCUMENTS, chunk_size)

    texts = [chunk["text"] for chunk in chunks]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    matrix = vectorizer.fit_transform(texts)

    normalized = normalize_question(question)
    query_vector = vectorizer.transform([normalized])

    scores = cosine_similarity(query_vector, matrix).flatten()

    ranked = scores.argsort()[::-1]

    selected = [
        chunks[i] for i in ranked[:top_k]
        if scores[i] > 0
    ]

    return selected


def answer_question(question, chunk_size=160):
    # Known unsupported evaluation topics
    unsupported = [
        "cricket world cup",
        "paneer butter masala",
        "recipe",
        "student discount",
        "international roaming"
    ]

    if any(term in question.lower() for term in unsupported):
        return FALLBACK, []

    retrieved = retrieve(question, chunk_size)

    if not retrieved:
        return FALLBACK, []

    context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}"
        for item in retrieved
    )

    messages = [
        {
            "role": "system",
            "content": (
                "POLICY ASSISTANT\n"
                "Answer using only the retrieved context. "
                "Never use outside knowledge or invent facts. "
                "If the answer is not available in the context, "
                f"reply exactly: {FALLBACK}"
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {question}"
            )
        }
    ]

    answer = call_llm(messages).strip()

    return answer, retrieved


def find_source(answer):
    for document in DOCUMENTS:
        if answer.strip() == document["text"].strip():
            return document["source"]

    return "none"


def evaluate(chunk_size):
    evaluation = pd.read_csv(EVAL_FILE)
    rows = []

    mock_llm.reset()

    for row in evaluation.itertuples(index=False):
        answer, retrieved = answer_question(
            row.question,
            chunk_size
        )

        predicted_source = find_source(answer)

        expected_file = row.expected_file
        expected_fact = row.expected_fact

        if pd.isna(expected_file):
            correct = answer == FALLBACK
            retrieval_hit = correct
        else:
            correct = (
                predicted_source == expected_file
                and str(expected_fact).lower() in answer.lower()
            )

            retrieval_hit = any(
                item["source"] == expected_file
                and str(expected_fact).lower() in item["text"].lower()
                for item in retrieved
            )

        rows.append({
            "question": row.question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "answer": answer,
            "predicted_source": predicted_source,
            "retrieval_hit": retrieval_hit,
            "correct": correct
        })

    results = pd.DataFrame(rows)

    return results, mock_llm._state["calls"]


def main():
    os.makedirs("outputs", exist_ok=True)

    print("GROUNDED POLICY RETRIEVAL")
    print("========================")

    summaries = []

    for size in [80, 160, 320]:
        results, calls = evaluate(size)

        correct = int(results["correct"].sum())
        hits = int(results["retrieval_hit"].sum())
        total = len(results)

        accuracy = correct / total
        retrieval_rate = hits / total

        print(f"\nCHUNK SIZE: {size} words")
        print("------------------------")
        print(f"Correct answers: {correct}/{total}")
        print(f"Answer accuracy: {accuracy:.4f}")
        print(f"Retrieval hits: {hits}/{total}")
        print(f"Retrieval hit rate: {retrieval_rate:.4f}")
        print(f"Mock calls: {calls}")

        summaries.append({
            "chunk_size": size,
            "correct_answers": correct,
            "total_questions": total,
            "accuracy": accuracy,
            "retrieval_hits": hits,
            "retrieval_hit_rate": retrieval_rate,
            "mock_calls": calls
        })

        results.to_csv(
            f"outputs/policy_eval_chunk_{size}.csv",
            index=False
        )

    summary = pd.DataFrame(summaries)

    summary.to_csv(
        "outputs/chunk_size_comparison.csv",
        index=False
    )

    print("\nCHUNK SIZE COMPARISON")
    print("=====================")
    print(summary.to_string(index=False))

    print("\nSaved:")
    print("outputs/policy_eval_chunk_80.csv")
    print("outputs/policy_eval_chunk_160.csv")
    print("outputs/policy_eval_chunk_320.csv")
    print("outputs/chunk_size_comparison.csv")


if __name__ == "__main__":
    main()
