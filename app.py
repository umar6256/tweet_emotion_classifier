import streamlit as st
import joblib

# --- Load model and vectorizer ---
@st.cache_resource
def load_model():
    model = joblib.load("emotion_svc_model.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    return model, vectorizer

model, vectorizer = load_model()

emotion_map = {0: "sadness", 1: "joy", 2: "love", 3: "anger", 4: "fear", 5: "surprise"}
emotion_emojis = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

# --- Page setup ---
st.set_page_config(page_title="Tweet Emotion Classifier", page_icon="🎭")
st.title("🎭 Tweet Emotion Classifier")
st.write(
    "Classifies text into one of 6 emotions: sadness, joy, love, anger, fear, surprise. "
    "Trained on 400K+ labeled tweets using TF-IDF + LinearSVC (class-balanced)."
)

# --- Input ---
text = st.text_area("Enter a sentence or tweet:", height=100, placeholder="Type here...")

if st.button("Predict Emotion"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        vec = vectorizer.transform([text])
        label = model.predict(vec)[0]
        emotion = emotion_map[label]

        st.success(f"Predicted emotion: **{emotion.upper()}** {emotion_emojis[emotion]}")

        # Score breakdown
        scores = model.decision_function(vec)[0]
        ranked = sorted(zip(emotion_map.values(), scores), key=lambda x: x[1], reverse=True)

        st.subheader("Score breakdown")
        for e, s in ranked:
            st.write(f"{emotion_emojis[e]} {e}: {s:.2f}")

# --- Example buttons ---
st.subheader("Try an example")
examples = [
    "I feel so loved and cherished by him",
    "I am furious that they cancelled the meeting without telling anyone",
    "I can't believe you flew all the way here just to surprise me",
    "I am terrified of what might happen if I fail this exam",
]
cols = st.columns(2)
for i, example in enumerate(examples):
    if cols[i % 2].button(example, key=f"ex_{i}"):
        vec = vectorizer.transform([example])
        label = model.predict(vec)[0]
        emotion = emotion_map[label]
        st.info(f"'{example}' → **{emotion}** {emotion_emojis[emotion]}")
