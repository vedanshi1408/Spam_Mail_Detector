import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset/SMSSpamCollection", sep="\t", names=["label", "message"])

# Convert labels
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df["message"],
    df["label"],
    test_size=0.2,
    random_state=42
)

# Convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english")
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test accuracy
prediction = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, prediction))

# User input
while True:
    msg = input("\nEnter message (or type 'exit'): ")
    if msg.lower() == "exit":
        break

    data = vectorizer.transform([msg])
    result = model.predict(data)[0]

    if result == 1:
        print("🚨 SPAM")
    else:
        print("✅ HAM (Not Spam)")