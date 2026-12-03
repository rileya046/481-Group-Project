from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
import pandas as pd
import numpy as np


# import dataset
### csv → DataFrame

SpamDataFrame = pd.read_csv("emails.csv")
SpamDataFrame = SpamDataFrame.rename(columns={'Email Text': 'Message', 'Email Type': 'label'})

SpamDataFrame['label'] = SpamDataFrame['label'].map({'Safe Email': 0,'Phishing Email': 1})

# split training vs testing
### train_test_split — scikit-learn 1.6.0 documentation - sklearn 
X = ['Message']
y = ['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

# preprocessing
### CountVectorizer (lowercase / punctuation / stop words handled)
vectorizer = CountVectorizer()
X_train_vector.fit_transform(X_train)
X_text_vector = vectorizer.transform(X_test)

# words = {}
# add all words to dictionary
# for (i=0; i < csv.length(); i++) {
#     for (j=0; j < csv[i].length; j++) {
#         if csv[i][j] not in words:
#             # add new word to words
#             # add whether word is spam or not spam
#     }
# }

# model training
### model = MultinomialNB() 
### model.fit(x_train, y_train)

# split words to phishing vs safe
### map to 0/1 for ease of evaluating
### map, key word value amount

