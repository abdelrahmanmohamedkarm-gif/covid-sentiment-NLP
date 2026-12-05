import re
import json
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

MODELS_DIR = "saved_models"

for pkg in ["stopwords", "wordnet", "punkt", "punkt_tab"]:
    nltk.download(pkg, quiet=True)

# ---------- Preprocessing for RNN / LSTM (same as the notebook) ----------
negation_words = {"not", "no", "nor", "never"}
stop_words = set(stopwords.words("english")) - negation_words
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    text = contractions.fix(str(text)).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")
    text = text.replace("#", " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    return " ".join(lemmatizer.lemmatize(t) for t in tokens if t not in stop_words)


# ---------- Light cleaning for BERT (same as the notebook) ----------
def light_clean(text):
    text = re.sub(r"http\S+|www\.\S+", " ", str(text))
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ---------- Loading (cached so models load once) ----------
@st.cache_resource
def load_label_encoder():
    with open(f"{MODELS_DIR}/label_encoder.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_keras_assets(model_file):
    from tensorflow.keras.models import load_model
    model = load_model(f"{MODELS_DIR}/{model_file}")
    with open(f"{MODELS_DIR}/keras_tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)
    with open(f"{MODELS_DIR}/sequence_config.json") as f:
        cfg = json.load(f)
    return model, tokenizer, cfg


@st.cache_resource
def load_bert_assets():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    path = f"{MODELS_DIR}/bert_sentiment_model"
    return (AutoTokenizer.from_pretrained(path),
            AutoModelForSequenceClassification.from_pretrained(path).eval())


# ---------- Prediction ----------
def predict_keras(model_file, text):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    model, tokenizer, cfg = load_keras_assets(model_file)
    clean = preprocess_text(text)                       # preprocessing
    if not clean:
        return None
    seq = tokenizer.texts_to_sequences([clean])         # Keras tokenizer
    pad = pad_sequences(seq, maxlen=cfg["max_len"],     # padding
                        padding=cfg["padding"], truncating=cfg["truncating"])
    return model.predict(pad, verbose=0)[0]             # prediction


def predict_bert(text):
    import torch
    tokenizer, model = load_bert_assets()
    inputs = tokenizer(light_clean(text), return_tensors="pt",
                       truncation=True, max_length=128)  # BERT tokenizer
    with torch.no_grad():
        logits = model(**inputs).logits
    return torch.softmax(logits, dim=1)[0].numpy()


# ---------- UI ----------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="😷")
st.title("COVID-19 Tweet Sentiment Analysis")

label_encoder = load_label_encoder()
class_names = list(label_encoder.classes_)

model_choice = st.selectbox("Choose a model", ["BiLSTM", "Simple RNN", "DistilBERT"])
text = st.text_area("Enter a tweet or any text", height=150,
                    placeholder="e.g. Supermarkets are empty, people are panicking...")

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter some text first.")
    else:
        with st.spinner("Predicting..."):
            if model_choice == "BiLSTM":
                probs = predict_keras("lstm_model.keras", text)
            elif model_choice == "Simple RNN":
                probs = predict_keras("rnn_model.keras", text)
            else:
                probs = predict_bert(text)

        if probs is None:
            st.warning("The text is empty after cleaning. Try a longer sentence.")
        else:
            idx = int(np.argmax(probs))
            st.subheader(f"Predicted sentiment: {class_names[idx]}")
            st.metric("Confidence", f"{probs[idx] * 100:.2f}%")
            prob_df = pd.DataFrame({"Class": class_names,
                                    "Probability": probs}).set_index("Class")
            st.bar_chart(prob_df)
            st.dataframe(prob_df.style.format("{:.2%}"))
