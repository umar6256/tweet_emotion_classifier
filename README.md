# 🎭 Tweet Emotion Classifier

A machine learning project that classifies text into one of six emotions — **sadness, joy, love, anger, fear, and surprise** — trained on over 400,000 labeled tweets. Built with TF-IDF feature extraction and a class-balanced LinearSVC model, with deployments on both Hugging Face Spaces and Streamlit Community Cloud.

🔗 **Live Demos:**
- Hugging Face Space: `https://huggingface.co/spaces/YOUR_USERNAME/tweet-emotion-classifier`
- Streamlit App: `https://your-app-name.streamlit.app`

---

## 📌 Overview

Human emotion in text is nuanced and often skewed in real-world data — some emotions (like joy and sadness) dominate everyday language, while others (like surprise) are rare. This project tackles that imbalance head-on, comparing multiple models and techniques to build a classifier that performs well across *all* emotion categories, not just the most common ones.

## 📊 Dataset

- **Source:** [Twitter Emotion Classification Dataset](https://www.kaggle.com/datasets/aadyasingh55/twitter-emotion-classification-dataset) (Kaggle)
- **Size:** 416,809 labeled English-language tweets
- **Original research:** Based on the CARER dataset — Saravia et al., *"CARER: Contextualized Affect Representations for Emotion Recognition"*, EMNLP 2018

| Label | Emotion  | Count   |
|-------|----------|---------|
| 0     | Sadness  | 121,187 |
| 1     | Joy      | 141,067 |
| 2     | Love     | 34,554  |
| 3     | Anger    | 57,317  |
| 4     | Fear     | 47,712  |
| 5     | Surprise | 14,972  |

## 🛠️ Methodology

1. **Preprocessing** — Stratified train/test split (80/20) to preserve class ratios
2. **Feature Extraction** — TF-IDF vectorization with unigrams + bigrams, 30,000 max features, sublinear term frequency scaling
3. **Class Imbalance Handling** — `class_weight='balanced'` to prevent the model from ignoring minority emotions
4. **Model Comparison** — Evaluated three algorithms:
   - Multinomial Naive Bayes (baseline)
   - Logistic Regression (balanced)
   - LinearSVC (balanced)

## 📈 Results

| Model               | Accuracy | Macro F1 |
|----------------------|----------|----------|
| Naive Bayes (baseline)| 84.5%   | 0.758    |
| LinearSVC (balanced) | 89.7%    | 0.851    |
| **Logistic Regression (balanced)** | **90.1%** | **0.859** |

**Best model: Logistic Regression (balanced)** — per-class performance:

| Emotion  | Precision | Recall | F1-score |
|----------|-----------|--------|----------|
| Sadness  | 0.96      | 0.93   | 0.95     |
| Joy      | 0.97      | 0.89   | 0.93     |
| Love     | 0.73      | 0.92   | 0.81     |
| Anger    | 0.89      | 0.92   | 0.90     |
| Fear     | 0.83      | 0.85   | 0.84     |
| Surprise | 0.66      | 0.80   | 0.72     |

Balancing significantly improved recall on minority classes (love: 0.49 → 0.92, surprise: 0.34 → 0.80 versus the unbalanced baseline), at a modest precision tradeoff — a deliberate choice favoring not missing minority-emotion tweets.

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run locally (Streamlit)
```bash
streamlit run streamlit_app.py
```

### Run locally (Gradio)
```bash
python app.py
```

### Use the model directly in Python
```python
import joblib

model = joblib.load("emotion_svc_model.joblib")
vectorizer = joblib.load("tfidf_vectorizer.joblib")

emotion_map = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}

def predict_emotion(text):
    vec = vectorizer.transform([text])
    label = model.predict(vec)[0]
    return emotion_map[label]

print(predict_emotion("I can't believe this happened, I'm so shocked!"))
# Output: surprise
```

## 📁 Repository Structure

```
├── app.py                          # Gradio app (Hugging Face Spaces)
├── streamlit_app.py                # Streamlit app
├── requirements.txt                # Python dependencies
├── emotion_svc_model.joblib        # Trained LinearSVC model
├── tfidf_vectorizer.joblib         # Fitted TF-IDF vectorizer
├── training_notebook.ipynb         # Full training & evaluation notebook
└── README.md
```

## 🔮 Future Improvements

- Fine-tune a transformer model (e.g. DistilBERT) to capture semantic context beyond keyword matching, particularly for emotions like love/fear that are currently confused with joy/sadness
- Custom per-class weighting (softer than full `balanced`) to recover precision on love/surprise without losing recall
- Expand deployment with a custom frontend (Next.js on Vercel) calling the hosted model API

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- Dataset: [aadyasingh55 on Kaggle](https://www.kaggle.com/datasets/aadyasingh55/twitter-emotion-classification-dataset)
- Original research: Saravia et al. (2018), CARER: Contextualized Affect Representations for Emotion Recognition
