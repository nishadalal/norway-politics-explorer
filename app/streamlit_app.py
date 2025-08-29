import os
import json
import streamlit as st
from dotenv import load_dotenv


from rag import Retriever, Translator, Summarizer, NEUTRALITY_NOTICE


load_dotenv()


st.set_page_config(page_title="Norway Politics Explorer", layout="wide")


st.sidebar.title("Norway Politics Explorer")
st.sidebar.info(NEUTRALITY_NOTICE)


index_dir = os.getenv("INDEX_DIR", "data/index")
emb_model = os.getenv("EMB_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
trans_model = os.getenv("TRANSLATION_MODEL_NAME", "Helsinki-NLP/opus-mt-no-en")


@st.cache_resource
def get_retriever():
    return Retriever(index_dir, emb_model)


@st.cache_resource
def get_translator():
    return Translator(trans_model)


retriever = get_retriever()
translator = get_translator()
summarizer = Summarizer()


st.title("🔎 Neutral Policy Explorer (NO → EN)")


topic = st.selectbox("Topic (optional)", ["", "taxation", "healthcare", "education", "energy_oil_gas", "climate_environment", "immigration_integration", "transport", "EU_EEA"])
question = st.text_input("Ask in English or Norwegian", placeholder="Hva sier partiene om vindkraft i Norge?")


if st.button("Search") and question:
    retrieved = retriever.search(question, k=5)
    result = summarizer.summarize(question, retrieved, translator)
    st.subheader("Answer (English)")
    st.write(result["answer_en"])
    with st.expander("Original quotes (Norwegian)"):
        st.write(result["answer_no"])
    st.subheader("Citations")
    for c in result["citations"]:
        st.markdown(f"- **{c.get('title','Source')}** — {c.get('party','')}, {c.get('date','')} · <{c['url']}>")


st.divider()
st.caption("This tool does not recommend or rank parties. Sources: official party programmes (plus optional Stortinget data).")