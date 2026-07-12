import streamlit as st
import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("Fake Review Detection System")

review = st.text_area("Enter Your Review")

if st.button("Check Review"):
    review_vector = vectorizer.transform([review])
    prediction = model.predict(review_vector)

    if prediction[0] == 0:
        st.error("Fake Review")
    else:
        st.success("Genuine Review")