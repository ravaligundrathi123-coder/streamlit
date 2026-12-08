import streamlit as st
from intent import predict_intent

st.title("Intent Classifier")
text = st.text_input("Type a message")

if text:
    label, conf = predict_intent(text)
    st.write(f"**Intent:** {label}")
    st.write(f"**Confidence:** {conf:.2f}")