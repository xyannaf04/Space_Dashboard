import streamlit as st

st.title("Streamlit Works ✅")
air_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])