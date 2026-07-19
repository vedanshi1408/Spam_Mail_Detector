import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"]
)

# Convert labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Split dataset
X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english")

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Prediction
prediction = model.predict(X_test)

# Results
accuracy = accuracy_score(y_test, prediction)

print("=" * 50)
print("        SPAM MAIL DETECTOR")
print("=" * 50)

print(f"\nAccuracy : {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, prediction))

print("\nClassification Report:")
print(classification_report(y_test, prediction))

# User Input
while True:
    msg = input("\nEnter message (or type 'exit'): ")

    if msg.lower() == "exit":
        print("Thank you for using Spam Mail Detector!")
        break

    data = vectorizer.transform([msg])

    result = model.predict(data)[0]
    probability = model.predict_proba(data)[0]

    ham_confidence = probability[0] * 100
    spam_confidence = probability[1] * 100

    print("\nPrediction Result")
    print("-" * 30)

    if result == 1:
        print("🚨 SPAM")
        print(f"Confidence: {spam_confidence:.2f}%")
    else:
        print("✅ HAM (Not Spam)")
        print(f"Confidence: {ham_confidence:.2f}%")