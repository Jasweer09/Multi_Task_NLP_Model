import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow import keras
import numpy as np
import pickle

# ----------------------
# 1. Load preprocessing artifacts
# ----------------------

# load tokenizer (you should save it after training)
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = 50
stop_words = set(stopwords.words("english"))

# stopword removal function
def remove_stopwords(text: str) -> str:
    all_words = nltk.word_tokenize(text)
    filtered = [w for w in all_words if w.lower() not in stop_words]
    return " ".join(filtered)

# ----------------------
# 2. Load trained model
# ----------------------

model = keras.models.load_model("my_model.h5")


# ----------------------
# 3. FastAPI setup
# ----------------------

app = FastAPI(title="Multi-task NLP Model API")

class InputText(BaseModel):
    text: str

@app.post("/predict")
def predict(input_data: InputText):
    # preprocessing
    cleaned = remove_stopwords(input_data.text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding="post")

    predictions = model.predict({'emotion_input': padded,
                                 'voilence_input': padded,
                                 'hate_input': padded})
    print(predictions)
    print('predictions-0', predictions[0])
    print('predictions-1', predictions[1])
    print('predictions-2', predictions[2])
    emotion_pred = np.argmax(predictions[0], axis = 1)[0]
    voilence_pred = np.argmax(predictions[1], axis = 1)[0]
    hate_pred = np.argmax(predictions[2], axis = 1)[0]

    major_labels = ['Emotion', 'Violence', 'Hate']
    major_label_index = np.argmax([np.max(predictions[0]), np.max(predictions[1]), np.max(predictions[2])])
    major_label = major_labels[major_label_index]

    emotion_labels_text = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
    violence_labels_text = ['sexual_violence', 'physical_violence', 'emotional_violence', 'Harmful_traditional_practice', 'economic violence']
    hate_labels_text = ['offensive speech', 'Neither', 'Hate Speech']

    if major_label == 'Emotion':
        sub_label = emotion_labels_text[emotion_pred]
    elif major_label == 'Violence':
        sub_label = violence_labels_text[voilence_pred]
    else:
        sub_label = hate_labels_text[hate_pred]

    return major_label, sub_label
# ----------------------
# 4. Run server (for local testing)
# ----------------------

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
