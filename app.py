from flask import Flask, request, jsonify
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
import spacy

# Load models
with open('svm_model.pkl', 'rb') as f:
    svm_model = pickle.load(f)
with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf_vectorizer = pickle.load(f)
rnn_model = keras.models.load_model('rnn_model.h5')
nlp = spacy.load('en_core_web_sm')

# Preprocessing function
def preprocess_text(text):
    # Clean text
    clean = text
    clean = ''.join([ch if ch.isalpha() else ' ' for ch in clean])
    clean = ' '.join(clean.split())
    # Lemmatization
    doc = nlp(clean)
    lemma = ' '.join([token.lemma_ for token in doc])
    # Remove stopwords
    doc2 = nlp(lemma)
    out = ' '.join([token.text for token in doc2 if not token.is_stop])
    return out

app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    tweet = data.get('tweet', '')
    if not tweet:
        return jsonify({'error': 'No tweet provided'}), 400
    
    processed_tweet = preprocess_text(tweet)
    # SVM prediction
    X_tfidf = tfidf_vectorizer.transform([processed_tweet])
    svm_pred = int(svm_model.predict(X_tfidf)[0])

    # RNN preprocessing
    vocab_size = 10000
    sent_length = 20
    from tensorflow.keras.preprocessing.text import one_hot
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    one_hot_repr = one_hot(processed_tweet, vocab_size)
    padded = pad_sequences([one_hot_repr], maxlen=sent_length, padding='pre')
    rnn_pred = int(np.argmax(rnn_model.predict(padded), axis=1)[0])

    return jsonify({
        'svm_prediction': svm_pred,
        'rnn_prediction': rnn_pred
    })

if __name__ == '__main__':
    app.run(debug=True)
