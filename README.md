# 🧠 Multi-Task NLP Classification Project

This project demonstrates the development of a **multi-task NLP model** capable of performing three text classification tasks simultaneously:
1. Emotion Detection  
2. Violence Detection  
3. Hate Speech Detection  

The model was trained using **deep learning (LSTM)** and deployed with **FastAPI** to make it accessible via REST API.

---

## 📌 Project Overview
The goal of this project is to showcase how a single model can be trained to perform multiple NLP classification tasks at once. By sharing layers between tasks, the model benefits from transfer learning and improves performance compared to training each task separately.

The project covers the full pipeline:
- Collecting and preparing datasets  
- Preprocessing text data  
- Balancing imbalanced datasets  
- Building and training a multi-task LSTM model  
- Saving the model and preprocessing artifacts  
- Deploying the model with FastAPI for real-time inference  

---

## 📊 Datasets
We used three datasets to train the model:  

- **Emotion Dataset**: Contains text labeled with six emotions (sadness, joy, love, anger, fear, surprise).  
- **Violence Dataset**: Contains text related to five categories (sexual violence, physical violence, emotional violence, harmful traditional practice, economic violence).  
- **Hate Speech Dataset**: Contains text labeled as hate speech, offensive speech, or neither.  

To ensure fairness and performance, the datasets were balanced by sampling equal numbers of examples across classes.

---

## 🛠️ Data Preprocessing
Text preprocessing was a crucial step to ensure the model could understand and learn from the input data. The following steps were applied:

- Removal of unnecessary columns from the datasets.  
- Balancing datasets by sampling from each class.  
- Encoding text labels into numerical format.  
- Removing stopwords using the NLTK library.  
- Tokenizing text into sequences of numbers using Keras Tokenizer.  
- Padding all sequences to a fixed length for uniformity.  
- Saving the tokenizer to reuse during inference.  

---

## 🤖 Model Design
The model was designed using the following structure:

- **Three Input Layers**: One for each task (emotion, violence, hate speech).  
- **Shared Embedding Layer**: Converts words into dense vectors.  
- **Shared LSTM Layer**: Learns sequential patterns in text.  
- **Pooling and Dropout Layers**: Helps generalize and avoid overfitting.  
- **Task-specific Output Layers**:  
  - Emotion Detection: 6 output classes  
  - Violence Detection: 5 output classes  
  - Hate Speech Detection: 3 output classes  

This design allows the model to share knowledge across tasks while still producing task-specific outputs.

---

## 📈 Model Training
The model was compiled with:
- Optimizer: Adam  
- Loss Function: Sparse Categorical Crossentropy for each task  
- Metric: Accuracy  

The training process included:
- Batch size of 64  
- Multiple epochs with validation split  
- Dataset balancing to avoid bias  

After training, the model was saved as **my_model.h5** and the tokenizer as **tokenizer.pkl**.

---

## 🌐 Deployment with FastAPI
To make the model usable in real-world applications, it was deployed as an API using FastAPI.

- **Endpoint**: `/predict`  
- **Input**: A text string provided by the user.  
- **Processing**:  
  - The input text goes through the same preprocessing pipeline used in training.  
  - The text is passed into the model, which produces predictions for all three tasks.  
- **Output**: The predicted category is returned as a JSON response, including the major task label and the specific sub-label.  

This setup allows the model to be integrated into any application or tested directly via Swagger UI or cURL.

---

## 🧑‍💻 Skills Showcased
This project demonstrates expertise in the following areas:

- **Machine Learning & Deep Learning**: Building and training LSTM models.  
- **Natural Language Processing**: Preprocessing, tokenization, stopword removal, sequence padding.  
- **Multi-Task Learning**: Designing models with shared and task-specific layers.  
- **Data Engineering**: Balancing datasets, label encoding, pipeline creation.  
- **Model Deployment**: Building APIs with FastAPI, saving/loading models and artifacts.  
- **Software Engineering Practices**: Reproducibility, modular design, and scalability.  

---

## 📌 Results
- Successfully trained a multi-task LSTM model that can classify text across three tasks.  
- Achieved balanced performance across multiple datasets.  
- Enabled real-time inference with FastAPI, showcasing the full ML lifecycle: **from data → model → deployment**.  

---

## 🚀 Future Enhancements
- Train with pre-trained embeddings like GloVe or FastText.  
- Experiment with Transformer models (BERT, RoBERTa).  
- Deploy the FastAPI service on cloud platforms (AWS, GCP, Azure).  
- Containerize the application using Docker for easier scalability.  
- Add monitoring, logging, and CI/CD integration for production use.  

---

## 👤 Author
**Tadikonda Jasweer Naidu**  
M.S. in Computer Science, NAU  
AI/ML Engineer | Deep Learning | NLP | Model Deployment  

- [LinkedIn](https://linkedin.com/in/tadikonda-jasweer)  
- [GitHub](https://github.com/your-username)  

---
