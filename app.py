"""Streamlit demo of the pipeline results. Run: streamlit run app.py"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"


@st.cache_resource
def load_analyzer():
    """Load the text models once (only needed for the live test)."""
    from src.text.analyzer import TextAnalyzer
    return TextAnalyzer()


st.set_page_config(page_title="Lebanese Social Media Pipeline", layout="wide")
st.title("Lebanese Social Media: Specialised Models Pipeline")
text_tab, image_tab, speech_tab, compare_tab, live_tab = st.tabs(
    ["Text", "Images", "Speech", "Model comparison", "Try it"])

with text_tab:
    results = pd.read_csv(OUT / "text_results.csv")
    st.metric("Comments analysed", len(results))
    st.bar_chart(results["sentiment"].value_counts())
    choice = st.selectbox("Show comments", ["negative", "positive", "neutral"])
    st.dataframe(results[results["sentiment"] == choice][["text", "sentiment_score", "entities"]])
    st.subheader("Top entities")
    st.dataframe(pd.read_csv(OUT / "tables" / "top_entities.csv"))

with image_tab:
    objects = json.loads((OUT / "image_objects.json").read_text(encoding="utf-8"))
    name = st.selectbox("Image", list(objects))
    st.image(str(OUT / "annotated" / name))
    st.dataframe(pd.DataFrame(objects[name])[["class", "color", "size", "position", "confidence"]])

with speech_tab:
    track = st.selectbox("Track", sorted(p.stem for p in (DATA / "audio").glob("*.wav")))
    st.audio(str(DATA / "audio" / f"{track}.wav"))
    st.write((OUT / "transcripts" / f"{track}.txt").read_text(encoding="utf-8"))

with compare_tab:
    summary_path = OUT / "tables" / "model_comparison_summary.csv"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path))
        st.image(str(OUT / "figures" / "model_comparison.png"))
        compared = pd.read_csv(OUT / "tables" / "model_comparison.csv")
        st.subheader("Disagreements")
        st.dataframe(compared[compared["dialect_model"] != compared["msa_model"]])
    else:
        st.info("Run: python -m src.run_pipeline --steps compare")

with live_tab:
    comment = st.text_area("Write an Arabic comment")
    if st.button("Analyse") and comment.strip():
        from src.text.cleaning import TextCleaner
        st.json(load_analyzer().analyze([TextCleaner().clean(comment)])[0])
