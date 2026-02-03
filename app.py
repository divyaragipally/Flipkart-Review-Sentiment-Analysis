import streamlit as st
import pickle

# Load saved model and vectorizer
with open("tfidf.pkl", "rb") as f:
    tfidf = pickle.load(f)

with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)

# App UI
st.title("Flipkart Review Sentiment Analysis")
st.write("Enter a product review to predict sentiment")

# User input
review = st.text_area("Enter your review here")

if st.button("Predict Sentiment"):
    if review.strip() == "":
        st.warning("Please enter a review")
    else:
        review_tfidf = tfidf.transform([review])
        prediction = model.predict(review_tfidf)[0]

        if prediction == 1:
            st.success("😊 Positive Review")
        else:
            st.error("😞 Negative Review")
