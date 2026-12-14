"""Dry Bean Type Classifier: Streamlit app.
Run:  pip install streamlit scikit-learn pandas joblib
      streamlit run app.py
Needs bean_classifier.joblib (created by Dry_Bean_Classification.ipynb) in the same folder.
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dry Bean Classifier", page_icon="🫘", layout="wide")


@st.cache_resource
def load_bundle():
    return joblib.load(Path(__file__).parent / "bean_classifier.joblib")


bundle = load_bundle()
model, classes, features, examples = bundle["model"], bundle["classes"], bundle["features"], bundle["examples"]

LABELS = {
    "Area": "Area (pixels)", "Perimeter": "Perimeter", "MajorAxisLength": "Major axis length",
    "MinorAxisLength": "Minor axis length", "AspectRation": "Aspect ratio", "Eccentricity": "Eccentricity",
    "ConvexArea": "Convex area", "EquivDiameter": "Equivalent diameter", "Extent": "Extent",
    "Solidity": "Solidity", "roundness": "Roundness", "Compactness": "Compactness",
    "ShapeFactor1": "Shape factor 1", "ShapeFactor2": "Shape factor 2", "ShapeFactor3": "Shape factor 3",
    "ShapeFactor4": "Shape factor 4",
}

st.title("🫘 Dry Bean Type Classifier")
st.write("Enter the 16 shape measurements from the camera system and the model "
         "(tuned SVM, about 92% test accuracy) predicts the bean type.")

preset = st.selectbox("Pre-fill with a typical bean of type:", list(examples.index),
                      index=list(examples.index).index("DERMASON") if "DERMASON" in examples.index else 0)
defaults = examples.loc[preset]

values = {}
cols = st.columns(4)
for i, f in enumerate(features):
    v = float(defaults[f])
    step = 10.0 ** (len(str(int(abs(v)))) - 3) if v >= 100 else (0.001 if v >= 0.1 else 0.00001)
    fmt = "%.0f" if v >= 1000 else ("%.3f" if v >= 0.1 else "%.6f")
    values[f] = cols[i % 4].number_input(LABELS.get(f, f), value=v, min_value=0.0, step=step, format=fmt, key=f"{preset}_{f}")

if st.button("Classify bean", type="primary"):
    row = pd.DataFrame([values])[features]
    proba = model.predict_proba(row)[0]
    pred = classes[int(proba.argmax())]
    conf = float(proba.max())
    st.success(f"Predicted bean type: **{pred}**  (confidence {conf:.1%})")
    if conf < 0.6:
        st.warning("Low confidence: this bean looks like more than one type. Consider a manual check.")
    probs = pd.DataFrame({"Bean type": classes, "Probability": proba}).sort_values("Probability", ascending=False)
    st.bar_chart(probs.set_index("Bean type"))
    st.dataframe(probs.style.format({"Probability": "{:.1%}"}), hide_index=True)
