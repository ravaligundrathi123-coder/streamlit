from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
import joblib, os

def train():
    ds = load_dataset("mteb/banking77")
    X_train, y_train = ds["train"]["text"], ds["train"]["label_text"]
    X_test, y_test = ds["test"]["text"], ds["test"]["label_text"]

    # Baseline: TF-IDF + logistic regression
    tfidf = TfidfVectorizer(ngram_range=(1, 2))
    base = LogisticRegression(max_iter=1000)
    base.fit(tfidf.fit_transform(X_train), y_train)
    base_acc = accuracy_score(y_test, base.predict(tfidf.transform(X_test)))
    print("Baseline accuracy:", base_acc)

    # Main model: sentence embeddings + logistic regression
    enc = SentenceTransformer("all-MiniLM-L6-v2")
    Xtr = enc.encode(X_train, show_progress_bar=True)
    Xte = enc.encode(X_test)
    clf = LogisticRegression(max_iter=2000, C=10)
    clf.fit(Xtr, y_train)
    acc = accuracy_score(y_test, clf.predict(Xte))
    print("Main model accuracy:", acc)

    os.makedirs("models", exist_ok=True)
    joblib.dump(clf, "models/intent_clf.joblib")

_enc, _clf = None, None

def predict_intent(text):
    global _enc, _clf
    if _enc is None:
        _enc = SentenceTransformer("all-MiniLM-L6-v2")
        _clf = joblib.load("models/intent_clf.joblib")
    probs = _clf.predict_proba(_enc.encode([text]))[0]
    i = probs.argmax()
    return _clf.classes_[i], float(probs[i])

if __name__ == "__main__":
    train()

    