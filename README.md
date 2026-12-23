# 🩺 Symptom-Based Disease Prediction

An educational Machine Learning project that predicts possible diseases based on user-selected symptoms using Python and Scikit-learn, with an interactive Streamlit web application.

> **Disclaimer:** This project is developed for educational purposes only. It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice.

## 📌 Project Overview

Symptom-Based Disease Prediction is a machine learning project designed to explore how data science and machine learning can identify patterns between symptoms and diseases.

Users can select symptoms through an interactive web interface and explore the model's predictions.

The project covers the complete machine learning workflow, from data preprocessing and exploratory data analysis to model training, evaluation, and deployment through Streamlit.

## ✨ Key Features

- Symptom-based disease prediction.
- Interactive Streamlit web interface.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Training and comparison of multiple machine learning models.
- Five-fold stratified cross-validation.
- Model evaluation using classification metrics.
- Top-three prediction helper.
- Symptom severity information.
- Disease descriptions and precaution information.
- Visualizations and PDF project report.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Jupyter Notebook | Exploratory analysis |

## 📂 Project Structure

```text
Symptom-Based-Disease-Prediction/
│
├── app.py
├── train_model.py
├── dataset.csv
├── Symptom-severity.csv
├── symptom_Description.csv
├── symptom_precaution.csv
│
├── Symptom_Disease_Prediction.ipynb
├── project_report.md
├── report.pdf
├── requirements.txt
└── README.md
```

**Generated after model training:**

```text
models/
    model_bundle.joblib

outputs/
    Evaluation results and reports

visualizations/
    EDA charts and evaluation plots
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/faizanakhilshaikh/Symptom-Based-Disease-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Symptom-Based-Disease-Prediction
```

### 3. Create a virtual environment (recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Train the machine learning models

```bash
python train_model.py
```

This step generates the trained model artifacts, evaluation results, and visualizations required by the application.

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## 🧠 Machine Learning Workflow

The project follows these stages:

1. **Data Collection:** Load the supplied symptom and disease datasets.
2. **Data Preprocessing:** Clean the data and remove duplicate disease/symptom patterns.
3. **Exploratory Data Analysis:** Explore symptom distributions and dataset characteristics.
4. **Feature Preparation:** Convert symptom information into a machine-readable representation.
5. **Model Training:** Train and compare four machine learning estimators.
6. **Model Evaluation:** Evaluate models using classification metrics.
7. **Model Selection:** Use five-fold stratified cross-validation and macro F1-score.
8. **Application Development:** Integrate the selected model into a Streamlit interface.

## 📊 Model Evaluation

The project uses:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Confusion Matrix
- ROC-AUC (where applicable)

The dataset is evaluated using a stratified 80/20 holdout split with `random_state=42`.

Five-fold stratified cross-validation and macro F1-score are used for model selection.

**Important:** The dataset contains highly structured symptom combinations and relatively few unique patterns per disease. This can produce unusually high evaluation scores. A high score on this dataset does not establish real-world diagnostic accuracy.

## 📁 Dataset Information

The project uses four CSV files:

| File | Description |
|---|---|
| `dataset.csv` | Disease and symptom records |
| `Symptom-severity.csv` | Symptom severity weights |
| `symptom_Description.csv` | Disease descriptions |
| `symptom_precaution.csv` | Disease-related precautions |

## 🔮 Future Improvements

- Improve prediction robustness using more diverse datasets.
- Explore additional machine learning algorithms.
- Improve the user interface and user experience.
- Add interactive evaluation visualizations.
- Investigate model explainability techniques.
- Explore multilingual symptom input.
## 🖥️ Application Preview

### Symptom Selection

Users can select multiple symptoms through the interactive interface before requesting a disease prediction.

![Symptom Selection](screenshots/prediction-input.webp)

### Prediction Results

The application displays ranked predictions along with model probability scores, disease descriptions, and dataset-provided precautions.

![Prediction Results](screenshots/prediction-results.webp)

*Note: Model probability scores represent the model's output across dataset disease labels. They are not calibrated estimates of an individual's likelihood of having a disease.*
## 👨‍💻 Author

**Faizan Shaikh**

Computer Science Engineering Student

- GitHub: https://github.com/faizanakhilshaikh

## ⚠️ Disclaimer

This project is strictly an academic machine learning demonstration. Predictions are based on patterns in the supplied dataset and are not clinically validated. Always consult qualified healthcare professionals for medical concerns.

---

⭐ If you find this project interesting, consider giving the repository a star!

clinically validated scale.
