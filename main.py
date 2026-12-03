import pandas as pd
import numpy as np
import nltk
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("stopwords")
nltk.download("punkt")
nltk.download("punkt_tab")

# import dataset
### csv → DataFrame

SpamDataFrame = pd.read_csv("emails.csv")
SpamDataFrame = SpamDataFrame.rename(columns={'Email Text': 'Message', 'Email Type': 'label'})

SpamDataFrame = SpamDataFrame.dropna(subset=['Message', 'label'])
SpamDataFrame = SpamDataFrame.drop_duplicates()

SpamDataFrame['label'] = SpamDataFrame['label'].map({'Safe Email': 0,'Phishing Email': 1})

# split training vs testing
### train_test_split — scikit-learn 1.6.0 documentation - sklearn 
X = SpamDataFrame['Message']
y = SpamDataFrame['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# preprocessing
### CountVectorizer (lowercase / punctuation / stop words handled)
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

vectorizer = CountVectorizer()
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# model training
### model = MultinomialNB() 
### model.fit(x_train, y_train)

# split words to phishing vs safe
### map to 0/1 for ease of evaluating
### map, key word value amount