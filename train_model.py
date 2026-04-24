import re
import pickle
import nltk
import warnings
warnings.filterwarnings('ignore')

from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                            confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')

def load_data(filepath, max_rows=100000):
    texts, labels = [], []
    with open(filepath, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            label = 1 if line.startswith('__label__2') else 0
            text = line[11:].strip()
            texts.append(text)
            labels.append(label)
    return texts, labels

print("Loading data...")
train_texts, train_labels = load_data(r'dataset\train.ft.txt', max_rows=100000)
test_texts,  test_labels  = load_data(r'dataset\test.ft.txt',  max_rows=20000)
print(f"Train: {len(train_texts)} | Test: {len(test_texts)}")

stop_words = set(stopwords.words('english'))
negation_words = {
    "not", "no", "never", "neither", "nor",
    "nothing", "nowhere", "hardly", "barely", "without"
}
stop_words = stop_words - negation_words

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

print("Cleaning text...")
train_clean = [preprocess(t) for t in train_texts]
test_clean  = [preprocess(t) for t in test_texts]
print("Done cleaning!")


print("Extracting TF-IDF features...")
tfidf = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 2),     # bigrams for better accuracy
    sublinear_tf=True        # log scaling for better results
)
X_train = tfidf.fit_transform(train_clean)
X_test  = tfidf.transform(test_clean)
print("Feature extraction done!")


print("Training Logistic Regression model...")
model = LogisticRegression(
    max_iter=1000,
    C=1.0,
    solver='lbfgs',
    class_weight='balanced'  # handles any class imbalance
)
model.fit(X_train, train_labels)
print("Training complete!")


y_pred = model.predict(X_test)
acc = accuracy_score(test_labels, y_pred)

print(f"\n✅ Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(test_labels, y_pred,
    target_names=['Negative', 'Positive']))


cm = confusion_matrix(test_labels, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig('static/confusion_matrix.png')
print("Confusion matrix saved in static/")


pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(tfidf,  open('tfidf.pkl',  'wb'))
print("\nmodel.pkl saved!")
print("tfidf.pkl saved!")
print("\nAll done! Now run: python app.py")