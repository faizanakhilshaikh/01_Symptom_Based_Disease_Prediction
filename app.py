"""Streamlit interface for the educational symptom-pattern classifier."""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import normalize_symptom, symptom_severity_score


ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = ROOT / "models" / "model_bundle.joblib"


@st.cache_resource
def load_bundle():
    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            "Trained model files are missing. Run `python train_model.py` first."
        )
    return joblib.load(BUNDLE_PATH)


def display_prediction(bundle: dict, selected_symptoms: list[str]) -> list[dict]:
    """Create the model input row and return its three highest class scores."""
    normalized = {normalize_symptom(item) for item in selected_symptoms}
    row = pd.DataFrame(
        [[int(feature in normalized) for feature in bundle["feature_names"]]],
        columns=bundle["feature_names"],
    )
    probabilities = bundle["model"].predict_proba(row)[0]
    classes = bundle["model"].classes_
    indices = probabilities.argsort()[::-1][:3]
    return [
        {
            "disease": bundle["class_names"][int(classes[index])],
            "probability": float(probabilities[index]),
        }
        for index in indices
    ]


def render_home():
    st.title("Symptom-Based Disease Prediction")
    st.write(
        "An academic machine-learning prototype that compares selected symptoms "
        "with patterns in a public dataset and ranks three possible disease labels."
    )
    st.info(
        "This tool is for educational demonstration only. It cannot diagnose, rule "
        "out, or treat a medical condition. Do not use its predictions to make "
        "health decisions."
    )
    st.subheader("How it works")
    st.markdown(
        "1. Select symptoms from the cleaned dataset vocabulary.\n"
        "2. The selected values are converted to binary features.\n"
        "3. A trained model returns ranked class probabilities, matching descriptions "
        "and dataset precautions.\n"
        "4. A separate average of available dataset severity weights is shown."
    )
    st.caption(
        "The symptom severity score is a dataset-derived arithmetic average, not a "
        "clinical assessment. Contact a qualified health professional for advice."
    )


def render_predict(bundle: dict):
    st.title("Explore a symptom pattern")
    st.warning(
        "Predictions are not medical advice. If symptoms are severe, sudden, or "
        "worsening, seek care from a qualified clinician; use local emergency "
        "services for emergencies."
    )
    symptoms = st.multiselect(
        "Search and select one or more symptoms",
        options=bundle["feature_names"],
        format_func=lambda value: value.replace("_", " ").replace(".1", " (alternate)").title(),
        help="These options come from the supplied dataset; a real patient may have symptoms not listed here.",
    )
    if st.button("Predict disease", type="primary", disabled=not symptoms):
        predictions = display_prediction(bundle, symptoms)
        severity = symptom_severity_score(symptoms, bundle["severity"])
        st.subheader("Top three dataset matches")
        for rank, prediction in enumerate(predictions, start=1):
            disease = prediction["disease"]
            with st.container(border=True):
                st.markdown(f"### {rank}. {disease}")
                st.progress(prediction["probability"])
                st.write(f"Model probability: **{prediction['probability']:.1%}**")
                st.caption(
                    "This is a model probability across the dataset's disease labels, "
                    "not a patient's probability of having the disease."
                )
                description = bundle["descriptions"].get(disease)
                st.write(description or "No description was supplied for this label.")
                precautions = bundle["precautions"].get(disease, [])
                if precautions:
                    st.markdown("**Dataset precautions (not medical advice)**")
                    for precaution in precautions:
                        st.markdown(f"- {precaution}")
                else:
                    st.caption("No precautionary notes were supplied for this label.")

        st.subheader("Dataset symptom severity score")
        if severity["score"] is None:
            st.write("No selected symptom had a matching severity weight.")
        else:
            st.metric("Mean supplied weight", f"{severity['score']:.2f}")
            st.write(
                f"Calculated as the arithmetic mean of the supplied weights for "
                f"{severity['known_symptom_count']} of {severity['total_symptom_count']} selected symptoms."
            )
        if severity["unweighted_symptoms"]:
            st.caption(
                "No supplied severity weight for: "
                + ", ".join(severity["unweighted_symptoms"])
                + ". These symptoms are excluded from the mean."
            )
        st.caption(
            "The supplied weights are dataset annotations only. This score is not "
            "clinically validated and must not be used to judge urgency or severity."
        )


def render_about(bundle: dict):
    st.title("About this project")
    st.markdown(
        "- **Dataset:** Kaggle Disease Symptom Prediction dataset and accompanying "
        "severity, description, and precaution CSVs.\n"
        "- **Algorithms:** Decision Tree, Random Forest, SVM, and K-Nearest Neighbors.\n"
        "- **Evaluation:** stratified 80/20 holdout, five-fold GridSearchCV; SVM and "
        "KNN use feature scaling.\n"
        f"- **Selected model:** {bundle['model_name']} (selected using five-fold "
        "cross-validation macro F1; holdout metrics are reported independently).\n"
    )
    st.dataframe(pd.DataFrame(bundle["metrics"]), hide_index=True)
    diagnostics = bundle["diagnostics"]
    st.write(
        f"After normalization and duplicate removal: {diagnostics['cleaned_rows']:,} "
        f"distinct patterns, {diagnostics['disease_count']} diseases, and "
        f"{diagnostics['symptom_count']} symptom features."
    )
    st.markdown(
        "### Limitations\n"
        "The source repeats symptom patterns extensively. Removing exact duplicates "
        "before splitting avoids one important form of data leakage but leaves very "
        "few unique examples per class. Its highly structured symptom combinations "
        "can be unusually separable; a perfect score on this small holdout is not "
        "evidence of real-world accuracy. This curated dataset does not represent "
        "real-world disease prevalence, noisy symptom reports, or clinical complexity. "
        "Model probabilities may not be calibrated; dataset precautions are not "
        "individualized treatment recommendations. The mean severity weight is not a "
        "validated medical scale. No output replaces professional medical care."
    )


def main():
    st.set_page_config(
        page_title="Symptom-Based Disease Prediction",
        page_icon="🩺",
        layout="wide",
    )
    try:
        bundle = load_bundle()
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.stop()

    page = st.sidebar.radio("Navigation", ["Home", "Predict", "About"])
    if page == "Home":
        render_home()
    elif page == "Predict":
        render_predict(bundle)
    else:
        render_about(bundle)


if __name__ == "__main__":
    main()
