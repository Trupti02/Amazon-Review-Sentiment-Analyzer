from flask import Flask, render_template, request
import pickle
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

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

def predict_sentiment(review_text):
    cleaned    = preprocess(review_text)
    vectorized = tfidf.transform([cleaned])
    pred       = model.predict(vectorized)[0]
    proba      = model.predict_proba(vectorized)[0]
    confidence = round(max(proba) * 100, 2)
    label      = 'Positive' if pred == 1 else 'Negative'
    return label, confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form.get('review')
    prediction, confidence = predict_sentiment(review)
    emoji = '😊' if prediction == 'Positive' else '😞'
    color = 'positive' if prediction == 'Positive' else 'negative'
    return render_template(
        'result.html',
        review=review,
        prediction=prediction,
        confidence=confidence,
        emoji=emoji,
        color=color
    )

if __name__ == '__main__':
    app.run(debug=True)