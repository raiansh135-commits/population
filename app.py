from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Death Rates by Country and Cause.csv"
MODEL_PATH = BASE_DIR / "Death Rates by Country and Cause.csv.pkl"

COUNTRY_COLUMN = "DIM_COUNTRY_CODE"
CAUSE_COLUMN = "DIM_GHECAUSE_TITLE"
TARGET_COLUMN = "VAL_DTHS_RATE100K_NUMERIC"


@st.cache_data
def load_options():
    data = pd.read_csv(DATA_PATH, usecols=[COUNTRY_COLUMN, CAUSE_COLUMN])
    countries = sorted(data[COUNTRY_COLUMN].dropna().unique().tolist())
    causes = sorted(data[CAUSE_COLUMN].dropna().unique().tolist())
    return countries, causes


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict(country, cause):
    input_data = pd.DataFrame(
        [{COUNTRY_COLUMN: country, CAUSE_COLUMN: cause}]
    )
    prediction = load_model().predict(input_data)[0]
    return max(0.0, float(prediction))


st.set_page_config(
    page_title="Death Rate Predictor",
    page_icon="🏥",
    layout="centered",
)

st.title("🏥 Death Rate Predictor")
st.write(
    "Estimate the death rate per 100,000 people for a country and cause "
    "using the trained machine-learning model."
)

try:
    countries, causes = load_options()
except Exception as exc:
    st.error(f"Could not load the dataset options: {exc}")
    st.stop()

with st.form("prediction_form"):
    country = st.selectbox(
        "Country code",
        countries,
        help="Three-letter country code from the training dataset.",
    )
    cause = st.selectbox(
        "Cause of death",
        causes,
        help="Cause title from the training dataset.",
    )
    submitted = st.form_submit_button("Predict death rate", type="primary")

if submitted:
    try:
        result = predict(country, cause)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        st.success("Prediction complete")
        st.metric(
            "Estimated death rate",
            f"{result:.2f} per 100,000",
        )
        st.caption(
            f"Country: {country} · Cause: {cause}"
        )

with st.expander("About this model"):
    st.write(
        "The model uses country code and cause of death as inputs. "
        "It was trained on the provided death-rate dataset and predicts "
        "the numeric death rate per 100,000 people."
    )
    st.code(
        "Input: DIM_COUNTRY_CODE, DIM_GHECAUSE_TITLE\n"
        "Output: VAL_DTHS_RATE100K_NUMERIC",
        language="text",
    )
