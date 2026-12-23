# Symptom-Based Disease Prediction — Project Report

## Overview
This academic prototype uses the supplied symptom/disease CSV data to rank three
candidate labels. It is not a diagnostic or treatment tool.

## Data preparation and method
The source contained 4,920 records, 41 disease labels,
and 131 distinct normalized symptom features. Exact repeated
disease/symptom patterns were removed (4,616 removed),
leaving 304 distinct patterns. Empty symptom cells were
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
**Random Forest**. Its test accuracy is 1.000,
macro precision 1.000,
macro recall 1.000,
macro F1 1.000,
and weighted F1 1.000.
Macro one-vs-rest ROC-AUC: 1.0.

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
