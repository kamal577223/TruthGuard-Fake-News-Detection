import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# sample dataset
data = {
    "text": [
        "Government confirms no airbase attack occurred",
        "Breaking: Indian airbase destroyed in attack",
        "Official sources deny viral claim about military loss",
        "Massive military base destroyed according to viral tweet"
    ],
    "label": [0, 1, 0, 1]  # 0 = real, 1 = fake
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

model = LogisticRegression()
model.fit(X, df["label"])

print("TruthGuard Fake News Detector")
print("--------------------------------")

while True:
    text = input("Enter news text: ")
    vec = vectorizer.transform([text])
    prediction = model.predict(vec)[0]

    if prediction == 1:
        print("Result: Potential Fake News")
    else:
        print("Result: Likely Verified Information")