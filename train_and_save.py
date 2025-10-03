import pandas as pd
import numpy as np
import spacy
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import one_hot
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import pickle

print("Loading dataset...")
df = pd.read_csv('labeleddata.csv')
print("Columns in dataset:", df.columns)

print("Dropping count columns...")
df.drop(columns=[
    'count',
    'hate_speech_count',
    'offensive_language_count',
    'neither_count'
], inplace=True)

print("Checking for null values...")
print(df.isna().sum())

print("Preprocessing tweets...")
df['processed_tweet'] = df['tweet'].str.replace(r'[^a-zA-Z]', ' ', regex=True)
df['processed_tweet_2'] = df['processed_tweet'].str.replace(r'[\s]+', ' ', regex=True)
df.drop(columns=['tweet', 'processed_tweet'], inplace=True)

nlp = spacy.load('en_core_web_sm')

def lemmatization(text):
    doc = nlp(text)
    return ' '.join([token.lemma_ for token in doc])

print("Applying lemmatization...")
df['lemma_tweet'] = df['processed_tweet_2'].apply(lemmatization)

def remove_stopwords(text):
    doc = nlp(text)
    return ' '.join([token.text for token in doc if not token.is_stop])

print("Removing stopwords...")
df['final_tweet'] = df['lemma_tweet'].apply(remove_stopwords)

print("Starting SVM training...")
tfidf_vectorizer = TfidfVectorizer(max_features=10000)
X_tfidf = tfidf_vectorizer.fit_transform(df['final_tweet'])

smote = SMOTE(sampling_strategy='minority')
X_svm, y_svm = smote.fit_resample(X_tfidf, df['class'])

X_train_svm, X_test_svm, y_train_svm, y_test_svm = train_test_split(X_svm, y_svm, test_size=0.2, random_state=42)

svm_model = SVC(kernel='linear', C=1.0)
svm_model.fit(X_train_svm, y_train_svm)

y_pred = svm_model.predict(X_test_svm)
print("SVM classification report:")
print(classification_report(y_test_svm, y_pred))
cf = confusion_matrix(y_test_svm, y_pred, normalize='true')
sns.heatmap(cf, annot=True, cmap='crest')
plt.xlabel('PREDICTED')
plt.ylabel('ACTUAL')
plt.show()

print("Saving SVM model and vectorizer...")
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(svm_model, f)
with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(tfidf_vectorizer, f)

print("Completed SVM training and evaluation. Proceeding to RNN...")

print("Preparing data for RNN training...")
vocab_size = 10000
sentence_length = 20

one_hot_repr = [one_hot(text, vocab_size) for text in df['final_tweet']]
padded_seq = pad_sequences(one_hot_repr, padding='pre', maxlen=sentence_length)

X_rnn = np.array(padded_seq)
y_rnn = np.array(df['class'])

X_rnn_resampled, y_rnn_resampled = smote.fit_resample(X_rnn, y_rnn)

X_train_rnn, X_test_rnn, y_train_rnn, y_test_rnn = train_test_split(X_rnn_resampled, y_rnn_resampled, test_size=0.2, random_state=42)

print("Building RNN model...")
rnn_model = keras.Sequential([
    keras.layers.Embedding(vocab_size, 50, input_length=sentence_length),
    keras.layers.SimpleRNN(100, return_sequences=True),
    keras.layers.SimpleRNN(50, return_sequences=True),
    keras.layers.SimpleRNN(50),
    keras.layers.Dense(3, activation='softmax')
])

rnn_model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Starting RNN training (1 epoch)...")
rnn_model.fit(X_train_rnn, y_train_rnn, epochs=1, batch_size=32, validation_data=(X_test_rnn, y_test_rnn))
print("Finished RNN training")

loss, accuracy = rnn_model.evaluate(X_test_rnn, y_test_rnn)
print(f'RNN Accuracy: {accuracy * 100:.2f}%')

pred_rnn = np.argmax(rnn_model.predict(X_test_rnn), axis=1)
print("RNN classification report:")
print(classification_report(y_test_rnn, pred_rnn))
cf_rnn = confusion_matrix(y_test_rnn, pred_rnn, normalize='true')
sns.heatmap(cf_rnn, annot=True, cmap='crest')
plt.xlabel('PREDICTED')
plt.ylabel('ACTUAL')
plt.show()

print("Saving RNN model...")
rnn_model.save('rnn_model.h5')

print("Training complete. Models saved.")
