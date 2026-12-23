"""Reproducible training, evaluation, and artifact generation for the project."""

from __future__ import annotations

import json
import re
from pathlib import Path
import textwrap

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.calibration import CalibratedClassifierCV


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"
VISUALIZATION_DIR = ROOT / "visualizations"
RANDOM_STATE = 42


def normalize_symptom(value: object) -> str:
    """Return a consistent feature key, or an empty string for a blank cell."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def load_and_clean_data() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Read the source files and produce deduplicated binary symptom features."""
    raw = pd.read_csv(ROOT / "dataset.csv")
    symptom_columns = [column for column in raw.columns if column.startswith("Symptom_")]
    raw["Disease"] = raw["Disease"].map(
        lambda value: str(value).strip() if pd.notna(value) else ""
    )

    for column in symptom_columns:
        raw[column] = raw[column].map(normalize_symptom)

    raw = raw.dropna(subset=["Disease"])
    raw = raw[raw["Disease"].ne("")].copy()

    symptom_rows = raw[symptom_columns].replace("", np.nan)
    symptom_rows = symptom_rows.apply(lambda row: sorted(set(row.dropna())), axis=1)
    raw["symptom_set"] = symptom_rows
    raw = raw[raw["symptom_set"].map(bool)].copy()

    before_deduplication = len(raw)
    raw["symptom_key"] = raw["symptom_set"].map(lambda values: tuple(values))
    raw = raw.drop_duplicates(subset=["Disease", "symptom_key"]).reset_index(drop=True)
    duplicates_removed = before_deduplication - len(raw)

    symptoms = sorted({symptom for values in raw["symptom_set"] for symptom in values})
    X = pd.DataFrame(
        [{symptom: int(symptom in values) for symptom in symptoms} for values in raw["symptom_set"]],
        columns=symptoms,
    )
    cleaned = X.copy()
    cleaned.insert(0, "Disease", raw["Disease"].to_numpy())
    cleaned_path = OUTPUT_DIR / "cleaned_dataset.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(cleaned_path, index=False)

    diagnostics = {
        "source_rows": int(before_deduplication),
        "duplicates_removed": int(duplicates_removed),
        "cleaned_rows": int(len(cleaned)),
        "disease_count": int(cleaned["Disease"].nunique()),
        "symptom_count": int(len(symptoms)),
        "missing_values_after_cleaning": int(cleaned.isna().sum().sum()),
    }
    return cleaned, symptoms, diagnostics


def load_reference_data() -> tuple[dict[str, str], dict[str, list[str]], dict[str, int]]:
    """Load descriptions, precautions, and severity weights into lookup maps."""
    descriptions_df = pd.read_csv(ROOT / "symptom_Description.csv").fillna("")
    precautions_df = pd.read_csv(ROOT / "symptom_precaution.csv").fillna("")
    severity_df = pd.read_csv(ROOT / "Symptom-severity.csv").fillna("")
    descriptions = {
        str(row.Disease).strip(): str(row.Description).strip()
        for row in descriptions_df.itertuples(index=False)
    }
    precautions = {}
    for row in precautions_df.itertuples(index=False):
        disease = str(row.Disease).strip()
        precautions[disease] = [
            str(value).strip()
            for value in row[1:]
            if str(value).strip() and str(value).strip().lower() != "nan"
        ]
    severity = {
        normalize_symptom(row.Symptom): int(float(row.weight))
        for row in severity_df.itertuples(index=False)
        if str(row.weight).strip()
    }
    return descriptions, precautions, severity


def symptom_severity_score(selected_symptoms: list[str], severity: dict[str, int]) -> dict:
    """Average known severity weights; missing weights are reported, not imputed."""
    normalized = [normalize_symptom(item) for item in selected_symptoms]
    weights = [severity[item] for item in normalized if item in severity]
    unweighted = [item for item in normalized if item not in severity]
    return {
        "score": float(np.mean(weights)) if weights else None,
        "known_symptom_count": len(weights),
        "total_symptom_count": len(normalized),
        "unweighted_symptoms": unweighted,
        "formula": "arithmetic mean of the supplied symptom weights",
    }


def write_pdf_report(results: pd.DataFrame, diagnostics: dict, summary: dict) -> None:
    """Write a concise two-page PDF report using matplotlib, already a dependency."""
    from matplotlib.backends.backend_pdf import PdfPages

    report_path = ROOT / "report.pdf"
    best_name = summary["best_model"]
    best = results.set_index("Model").loc[best_name]

    with PdfPages(report_path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.09, 0.06, 0.82, 0.88])
        ax.axis("off")
        ax.text(
            0.0, 1.0, "Symptom-Based Disease Prediction",
            fontsize=20, fontweight="bold", va="top",
        )
        ax.text(
            0.0, 0.95, "Academic machine-learning project report",
            fontsize=11, color="#555555", va="top",
        )
        ax.text(
            0.0, 0.90,
            "Purpose: rank disease labels from a selected symptom pattern for "
            "educational demonstration only. This system is not a diagnostic tool.",
            fontsize=10, va="top", wrap=True,
        )
        ax.text(0.0, 0.82, "Data and method", fontsize=14, fontweight="bold", va="top")
        method = (
            f"The supplied source has {diagnostics['source_rows']:,} records. After "
            f"normalizing symptom names and removing {diagnostics['duplicates_removed']:,} "
            f"repeated disease/symptom patterns, {diagnostics['cleaned_rows']:,} distinct "
            f"records remain across {diagnostics['disease_count']} diseases and "
            f"{diagnostics['symptom_count']} symptom features. Symptoms are represented "
            "as binary features. An 80/20 stratified holdout (random_state=42) is used. "
            "Decision Tree, Random Forest, SVM, and KNN are tuned with five-fold "
            "stratified cross-validation using macro F1; SVM and KNN scale features. "
            "The model is selected by CV macro F1, leaving the test set for independent "
            "final evaluation."
        )
        ax.text(0.0, 0.78, textwrap.fill(method, width=92), fontsize=10, va="top", linespacing=1.4)
        ax.text(0.0, 0.60, "Held-out model comparison", fontsize=14, fontweight="bold", va="top")
        table_data = [
            [
                row["Model"],
                f"{row['Accuracy']:.3f}",
                f"{row['F1 (macro)']:.3f}",
                f"{row['CV macro F1']:.3f}",
            ]
            for _, row in results.iterrows()
        ]
        table = ax.table(
            cellText=table_data,
            colLabels=["Model", "Accuracy", "Macro F1", "CV Macro F1"],
            cellLoc="center",
            colLoc="center",
            bbox=[0.0, 0.40, 1.0, 0.16],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        ax.text(
            0.0, 0.36,
            f"Selected by CV macro F1: {best_name}. Held-out accuracy "
            f"{best['Accuracy']:.3f}; macro precision {best['Precision (macro)']:.3f}; "
            f"macro recall {best['Recall (macro)']:.3f}; macro F1 "
            f"{best['F1 (macro)']:.3f}; weighted F1 {best['F1 (weighted)']:.3f}. "
            f"Macro one-vs-rest ROC-AUC: "
            f"{summary['test_roc_auc_ovr_macro'] if summary['test_roc_auc_ovr_macro'] is not None else 'not available'}.",
            fontsize=10, va="top", wrap=True,
        )
        ax.text(
            0.0, 0.23,
            "The test set contains only "
            f"{summary['test_rows']} records. Results should not be generalized to "
            "patients or clinical settings.",
            fontsize=10, va="top", wrap=True,
        )
        ax.text(0.0, 0.05, "Page 1 of 2", fontsize=8, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.09, 0.06, 0.82, 0.88])
        ax.axis("off")
        ax.text(0.0, 1.0, "Limitations and safe use", fontsize=20, fontweight="bold", va="top")
        caveat = (
            "The public dataset contains many repeated symptom patterns. Deduplicating "
            "before the split prevents exact-pattern leakage but leaves only a few "
            "distinct examples for some diseases. The curated symptom combinations are "
            "highly structured and may be unusually separable; a perfect score on this "
            "small holdout is not evidence of real-world accuracy. Five-fold "
            "cross-validation also warns that some classes have fewer training examples "
            "than folds. The dataset does not represent real disease prevalence, noisy "
            "symptom reporting, comorbidities, clinical examination, or diagnostic "
            "uncertainty, and there is no external or prospective validation. Predicted "
            "probabilities are model scores, not calibrated patient-specific risks."
        )
        ax.text(0.0, 0.94, textwrap.fill(caveat, width=92), fontsize=11, va="top", linespacing=1.6)
        ax.text(0.0, 0.70, "Severity score", fontsize=14, fontweight="bold", va="top")
        severity_note = (
            "The application averages the supplied Symptom-severity.csv weights for "
            "selected symptoms that have a matching weight. Symptoms without a supplied "
            "weight are excluded and identified. This dataset-derived average is not a "
            "clinically validated severity or urgency assessment."
        )
        ax.text(0.0, 0.66, textwrap.fill(severity_note, width=92), fontsize=11, va="top", linespacing=1.6)
        ax.text(0.0, 0.51, "Medical disclaimer", fontsize=14, fontweight="bold", va="top")
        disclaimer = (
            "This project is for academic demonstration only. Do not use its predictions "
            "or dataset precautions to make health or treatment decisions. Consult a "
            "qualified health professional about symptoms; use local emergency services "
            "for emergencies."
        )
        ax.text(0.0, 0.47, textwrap.fill(disclaimer, width=92), fontsize=11, va="top", linespacing=1.6)
        ax.text(0.0, 0.05, "Page 2 of 2", fontsize=8, color="#666666")
        pdf.savefig(fig)
        plt.close(fig)


def make_model_pipelines() -> dict[str, tuple[Pipeline, dict]]:
    """Create preprocessing/model pipelines and compact tuning grids."""
    return {
        "Decision Tree": (
            Pipeline([("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            {
                "classifier__max_depth": [None, 8, 16],
                "classifier__min_samples_leaf": [1, 2],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    (
                        "classifier",
                        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
                    )
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 16],
                "classifier__min_samples_leaf": [1, 2],
            },
        ),
        "SVM": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        CalibratedClassifierCV(
                            estimator=SVC(random_state=RANDOM_STATE),
                            method="sigmoid",
                            cv=3,
                        ),
                    ),
                ]
            ),
            {
                "classifier__estimator__C": [1, 10],
                "classifier__estimator__kernel": ["linear", "rbf"],
            },
        ),
        "K-Nearest Neighbors": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier()),
                ]
            ),
            {
                "classifier__n_neighbors": [3, 5],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
    }


def predict_top_three(
    model, symptoms: list[str], feature_names: list[str], class_names: list[str]
) -> list[dict]:
    """Predict the top three classes from a list of symptom feature keys."""
    selected = {normalize_symptom(symptom) for symptom in symptoms}
    row = pd.DataFrame(
        [[int(feature in selected) for feature in feature_names]],
        columns=feature_names,
    )
    probabilities = model.predict_proba(row)[0]
    classes = model.classes_
    indices = np.argsort(probabilities)[::-1][: min(3, len(classes))]
    return [
        {
            "disease": str(class_names[int(classes[index])]),
            "probability": float(probabilities[index]),
        }
        for index in indices
    ]


def run_training() -> dict:
    """Train/tune four classifiers, evaluate once on the held-out test set, save assets."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    data, feature_names, diagnostics = load_and_clean_data()
    X = data[feature_names]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(data["Disease"])
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # The source contains only a handful of unique examples per disease. Five-fold
    # stratification is retained as requested; sklearn warns when a class has <5 rows.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_specs = make_model_pipelines()
    fitted_models = {}
    rows = []
    predictions = {}
    for name, (pipeline, grid) in model_specs.items():
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        model = search.best_estimator_
        fitted_models[name] = model
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision (macro)": precision_score(
                    y_test, y_pred, average="macro", zero_division=0
                ),
                "Recall (macro)": recall_score(
                    y_test, y_pred, average="macro", zero_division=0
                ),
                "F1 (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
                "F1 (weighted)": f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                ),
                "CV macro F1": search.best_score_,
                "Best parameters": json.dumps(search.best_params_, sort_keys=True),
            }
        )
        joblib.dump(model, MODEL_DIR / f"{name.lower().replace(' ', '_').replace('-', '')}.joblib")

    results = pd.DataFrame(rows).sort_values(
        ["CV macro F1", "F1 (macro)", "Accuracy", "F1 (weighted)"],
        ascending=False,
        kind="mergesort",
    )
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    best_name = str(results.iloc[0]["Model"])
    best_model = fitted_models[best_name]
    best_prediction = predictions[best_name]

    descriptions, precautions, severity = load_reference_data()
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": feature_names,
        "class_names": list(label_encoder.classes_),
        "descriptions": descriptions,
        "precautions": precautions,
        "severity": severity,
        "diagnostics": diagnostics,
        "metrics": results.drop(columns=["Best parameters"]).to_dict(orient="records"),
    }
    joblib.dump(bundle, MODEL_DIR / "model_bundle.joblib")

    # Produce clean, labeled EDA charts with a short, data-driven observation below.
    disease_counts = data["Disease"].value_counts().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5))
    disease_counts.plot(kind="hist", bins=12, ax=ax, color="#2878B5")
    ax.set(title="Distribution of disease record counts", xlabel="Records per disease", ylabel="Disease classes")
    fig.text(0.01, 0.01, f"Observation: {len(disease_counts)} diseases are represented; class counts range from {disease_counts.min()} to {disease_counts.max()} after deduplication.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "disease_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 9))
    disease_counts.sort_values().plot(kind="barh", ax=ax, color="#2878B5")
    ax.set(title="Disease frequency", xlabel="Unique records", ylabel="")
    fig.text(0.01, 0.01, "Observation: class frequencies are not identical after duplicate rows are removed; the stratified split preserves representation.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "disease_frequency.png", dpi=160)
    plt.close(fig)

    symptom_counts = X.sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 6))
    symptom_counts.head(15).sort_values().plot(kind="barh", ax=ax, color="#35A16B")
    ax.set(title="15 most frequent symptoms", xlabel="Records containing symptom", ylabel="")
    fig.text(0.01, 0.01, "Observation: symptom frequency is uneven; frequent features occur in more cleaned records than the long tail.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "top_15_symptoms.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5))
    symptom_counts.plot(kind="hist", bins=15, ax=ax, color="#E39C37")
    ax.set(title="Symptom frequency distribution", xlabel="Records containing symptom", ylabel="Number of symptoms")
    fig.text(0.01, 0.01, "Observation: most symptoms occur in relatively few records, while a small number are more common.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "symptom_frequency_distribution.png", dpi=160)
    plt.close(fig)

    heatmap_features = symptom_counts.head(20).index
    correlation = X[heatmap_features].corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(correlation, cmap="vlag", center=0, ax=ax, square=True)
    ax.set_title("Co-occurrence relationships among the 20 most common symptoms")
    fig.text(0.01, 0.01, "Observation: correlations show co-occurrence in this dataset, not causal or clinical relationships.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "symptom_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    severity_df = pd.read_csv(ROOT / "Symptom-severity.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=severity_df, x="weight", color="#8064A2", ax=ax)
    ax.set(title="Distribution of dataset symptom severity weights", xlabel="Supplied weight", ylabel="Symptoms")
    fig.text(0.01, 0.01, "Observation: these integer weights are dataset annotations, not a validated clinical scale.")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(VISUALIZATION_DIR / "severity_weight_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    results.sort_values("Accuracy").plot(x="Model", y="Accuracy", kind="barh", legend=False, ax=ax, color="#2878B5")
    ax.set(title="Held-out accuracy comparison", xlabel="Accuracy", ylabel="")
    fig.tight_layout()
    fig.savefig(VISUALIZATION_DIR / "accuracy_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    results.sort_values("F1 (macro)").plot(x="Model", y="F1 (macro)", kind="barh", legend=False, ax=ax, color="#35A16B")
    ax.set(title="Held-out macro F1 comparison", xlabel="Macro F1", ylabel="")
    fig.tight_layout()
    fig.savefig(VISUALIZATION_DIR / "macro_f1_comparison.png", dpi=160)
    plt.close(fig)

    matrix = confusion_matrix(y_test, best_prediction, labels=np.arange(len(label_encoder.classes_)))
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(
        matrix,
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
        ax=ax,
    )
    ax.set(title=f"Confusion matrix — {best_name}", xlabel="Predicted disease", ylabel="Actual disease")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(VISUALIZATION_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(
        matrix, index=label_encoder.classes_, columns=label_encoder.classes_
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    y_test_binary = label_binarize(y_test, classes=np.arange(len(label_encoder.classes_)))
    best_probabilities = best_model.predict_proba(X_test)
    try:
        roc_auc = float(
            roc_auc_score(y_test_binary, best_probabilities, average="macro", multi_class="ovr")
        )
    except ValueError as exc:
        roc_auc = None
        roc_note = f"Macro one-vs-rest ROC-AUC could not be calculated: {exc}"
    else:
        roc_note = "Macro one-vs-rest ROC-AUC calculated from held-out class probabilities."
    (OUTPUT_DIR / "roc_auc.json").write_text(
        json.dumps({"strategy": "one-vs-rest", "average": "macro", "roc_auc": roc_auc, "note": roc_note}, indent=2),
        encoding="utf-8",
    )
    report = classification_report(
        y_test,
        best_prediction,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0,
    )
    (OUTPUT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")

    # Save the held-out metrics and the caveat that constrains their interpretation.
    summary = {
        "diagnostics": diagnostics,
        "best_model": best_name,
        "selection_rule": "highest five-fold cross-validation macro F1; holdout metrics are reported independently",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_roc_auc_ovr_macro": roc_auc,
        "roc_auc_note": roc_note,
        "limitation": (
            "The curated dataset has highly structured symptom combinations that can be unusually separable. "
            "Exact duplicate cases were removed before splitting, but only a few distinct records remain per "
            "disease and the 61-row holdout is small. A perfect score is therefore unstable and does not "
            "establish real-world diagnostic performance or generalize to new populations."
        ),
    }
    (OUTPUT_DIR / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_text = f"""# Symptom-Based Disease Prediction — Project Report

## Overview
This academic prototype uses the supplied symptom/disease CSV data to rank three
candidate labels. It is not a diagnostic or treatment tool.

## Data preparation and method
The source contained {diagnostics['source_rows']:,} records, {diagnostics['disease_count']} disease labels,
and {diagnostics['symptom_count']} distinct normalized symptom features. Exact repeated
disease/symptom patterns were removed ({diagnostics['duplicates_removed']:,} removed),
leaving {diagnostics['cleaned_rows']:,} distinct patterns. Empty symptom cells were
treated as absent and each symptom became a binary feature. A stratified 80/20 split
with random_state=42 was used. Four pipelines were tuned by five-fold stratified
cross-validation using macro F1; StandardScaler is included for SVM and KNN.
For the least frequent classes, only four examples remain in the training split,
so scikit-learn warns that every validation fold cannot represent every disease.
The best model is selected by cross-validation macro F1, leaving the test set
independent for final evaluation.

## Held-out evaluation
Best model selected by five-fold cross-validation macro F1; held-out metrics remain
an independent final evaluation:
**{best_name}**. Its test accuracy is {results.set_index('Model').loc[best_name, 'Accuracy']:.3f},
macro precision {results.set_index('Model').loc[best_name, 'Precision (macro)']:.3f},
macro recall {results.set_index('Model').loc[best_name, 'Recall (macro)']:.3f},
macro F1 {results.set_index('Model').loc[best_name, 'F1 (macro)']:.3f},
and weighted F1 {results.set_index('Model').loc[best_name, 'F1 (weighted)']:.3f}.
Macro one-vs-rest ROC-AUC: {roc_auc if roc_auc is not None else 'not available'}.

See `outputs/model_comparison.csv`, `outputs/classification_report.txt`,
`outputs/confusion_matrix.csv`, and the charts in `visualizations/` for full results.

## Important limitations
The supplied source repeats rows heavily. Deduplication prevents exact repeated
patterns from leaking between train and test, but also leaves very few distinct
examples per disease. Here, 243 training rows and 61 test rows produce a perfect
Random Forest score, but that result is not evidence of real-world accuracy: the
curated symptom combinations are highly structured and can be unusually
separable, and this small holdout gives little evidence about performance on new
populations. Cross-validation and held-out scores are therefore unstable and can
vary substantially with the split. The dataset does not represent real disease
prevalence, noisy symptom reporting, comorbidities, or the complexity of clinical
assessment, and has no external or prospective validation. Predicted class
probabilities are model scores, not calibrated patient-specific risks. The
severity score shown in the app is only the arithmetic mean of available supplied
symptom weights; it is not clinically validated. Seek a qualified clinician for
health concerns; emergencies require local emergency services.
"""
    (ROOT / "project_report.md").write_text(report_text, encoding="utf-8")
    write_pdf_report(results, diagnostics, summary)

    return {
        "data": data,
        "feature_names": feature_names,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "label_encoder": label_encoder,
        "models": fitted_models,
        "results": results,
        "best_name": best_name,
        "bundle": bundle,
        "summary": summary,
    }


if __name__ == "__main__":
    trained = run_training()
    print(trained["results"].to_string(index=False))
    print(f"\nBest model: {trained['best_name']}")
    print(f"Artifacts written to: {OUTPUT_DIR}")
