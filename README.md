# Symptom-Based Disease Prediction (Academic Prototype)

This project follows the requested `ML_Projects/01_...` organization and uses
the supplied symptom/disease CSV data to rank three dataset labels from selected
symptoms. It is an educational ML demonstration, not a medical diagnostic tool.

## Run locally

1. Use Python 3.10 or later.
2. Open a terminal in this project folder and install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Train and generate the cleaned data, evaluation results, visualizations,
   PDF report, and serialized models:

   ```powershell
   python train_model.py
   ```

4. Start the interface:

   ```powershell
   streamlit run app.py
   ```

5. To explore the workflow interactively, open
   `Symptom_Disease_Prediction.ipynb` in Jupyter and run all cells.

## Project files

- `dataset.csv`, `Symptom-severity.csv`, `symptom_Description.csv`, and
  `symptom_precaution.csv`: disease and supporting source data.
- `Symptom_Disease_Prediction.ipynb`: beginner-friendly walkthrough.
- `train_model.py`: cleaning, EDA, split, model tuning/evaluation, top-three
  prediction helper, and artifact generation.
- `app.py`: Streamlit front end; loads `models/model_bundle.joblib`.
- `models/`: four fitted estimators and the selected-model bundle.
- `visualizations/`: EDA charts, metric comparison charts, and confusion matrix.
- `outputs/`: cleaned binary data, model comparison, classification report,
  confusion-matrix CSV, ROC-AUC, and evaluation summary.
- `report.pdf` and `project_report.md`: concise methodology, evaluation, and
  limitations report in PDF and Markdown formats.

The project expects the four supplied CSV files beside `train_model.py`.
The randomized holdout is stratified (80/20, random_state=42); model selection
uses five-fold stratified cross-validation and macro F1 to select the model;
held-out metrics are not used to select it. Exact duplicate
disease/symptom patterns are removed before the split to avoid leakage. Because
few unique patterns remain per disease, metrics are unstable. The symptom
combinations are highly structured and may be unusually separable: a perfect
score on the small holdout is not evidence of real-world accuracy. The dataset
does not represent real-world prevalence, noisy symptom reporting, comorbidities,
or clinical assessment, so results must not be generalized to patients.

The severity display is the arithmetic mean of available `Symptom-severity.csv`
weights for the selected symptoms. It is a dataset-derived score, not a
clinically validated scale.
