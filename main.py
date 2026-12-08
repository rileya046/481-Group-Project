import pandas as pd
import nltk

from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download NLTK
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

# Import dataset
SpamDataFrame = pd.read_csv("emails.csv")

# Rename columns to match code
SpamDataFrame = SpamDataFrame.rename(columns={
    'text': 'Message', 'spam': 'label'
})

# Remove missing values and duplicates
SpamDataFrame = SpamDataFrame.dropna(subset=['Message', 'label'])
SpamDataFrame = SpamDataFrame.drop_duplicates(subset=['Message'])

# Check dataset
print("Total emails:", len(SpamDataFrame))
print("\nLabel distribution:")
print(SpamDataFrame["label"].value_counts())

# Split training vs testing
# train_test_split — scikit-learn 1.6.0 documentation - sklearn 
X = SpamDataFrame['Message']
y = SpamDataFrame['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

# Preprocessing
# CountVectorizer (lowercase / punctuation / stop words handled)
stop_words = set(stopwords.words("english"))

def remove_stopwords(text):
    tokens = word_tokenize(text.lower())
    filtered_tokens = [
        word for word in tokens
        if word not in stop_words
    ]
    return " ".join(filtered_tokens)

X_train = X_train.apply(remove_stopwords)
X_test = X_test.apply(remove_stopwords)

# Convert text into numerical features
vectorizer = CountVectorizer()
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Model training
model = MultinomialNB()
model.fit(X_train_vector, y_train)

# Model evalutation
predictions = model.predict(X_test_vector)

print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 Score:", f1_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not spam", "Spam"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# Predict a new email
def predict_email(message):
    processed_message = remove_stopwords(message)
    message_vector = vectorizer.transform([processed_message])

    prediction = model.predict(message_vector)[0]
    probabilities = model.predict_proba(message_vector)[0]

    if prediction == 1:
        print("Prediction: Spam")
        print(f"Confidence: {probabilities[1]:.2%}")
    else:
        print("Prediction: Not spam")
        print(f"Confidence: {probabilities[0]:.2%}")

# Working demonstration with user interaction
print("\n=== Spam Email Classifier ===")
while True:
    email = input("\nPaste an email (or type 'exit'): ")

    if email.strip().lower() == "exit":
        print("Exiting spam classifier...")
        break
    if not email.strip():
        print("Please enter an email.")
        continue

    predict_email(email)