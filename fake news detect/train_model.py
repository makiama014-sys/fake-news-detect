import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

df = pd.read_csv("news.csv")

X = df["text"]
y = df["label"]

model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", LogisticRegression(max_iter=400))
])

model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained using news.csv successfully!")
