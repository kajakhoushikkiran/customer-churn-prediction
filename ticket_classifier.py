
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Load ticket data
df = pd.read_csv("data/raw/tickets.csv")

# Features and target
X = df["text"]
y = df["true_category"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build classification pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("TICKET CLASSIFICATION RESULTS")
print("=============================")

print("\nAccuracy:", round(
    accuracy_score(y_test, predictions), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/ticket_classifier.pkl"
)

# Save predictions
os.makedirs("reports", exist_ok=True)

results = pd.DataFrame({
    "actual_category": y_test.values,
    "predicted_category": predictions
})

results.to_csv(
    "reports/ticket_classification_results.csv",
    index=False
)

print("\nTicket classifier saved successfully!")
