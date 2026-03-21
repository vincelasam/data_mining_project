# 🩺 Diabetes Risk Prediction

> A data mining project that predicts diabetes risk from biomedical markers — built for COMP 035: Data Mining, Polytechnic University of the Philippines.

---

## 📌 Overview

This system allows users to input their personal biomedical measurements and receive an **immediate diabetes risk classification** — *Diabetic*, *Non-Diabetic*, or *Prediabetic* — along with visual comparisons against a real patient dataset.

The model is trained on the [Kaggle Diabetes Prediction Dataset](https://www.kaggle.com/datasets/marshalpatel3558/diabetes-prediction-dataset-legit-dataset) (1,000 patients) using a **Random Forest Classifier** with demographic-aware feature engineering. It achieves **98.3% model accuracy**.

---

## 🖥️ Features

- **Risk Assessment Form** — input age, gender, and 9 biomedical markers (HbA1c, BMI, cholesterol, etc.)
- **Instant Prediction** — classified as Diabetic / Non-Diabetic / Prediabetic with probability scores
- **6 Auto-Generated Visualizations** per prediction:
  - Risk Probability Breakdown
  - Your Values vs. Dataset Distribution
  - Biomarker Radar Chart
  - BMI vs. HbA1c Position Plot
  - Age Bracket Distribution
  - Feature Correlation Heatmap
- **Dataset Overview Dashboard** — class distribution and average biomarkers by class
- **SMOTE Balancing** — handles severe class imbalance (844 Diabetic / 103 Non-Diabetic / 53 Prediabetic)
- **Gender × Age Interaction Features** — 18 demographic-specific features for better personalized prediction

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend / ML | Python, scikit-learn, imbalanced-learn, pandas, NumPy |
| Data Analysis | Jupyter Notebook |
| Visualization | Matplotlib |
| Frontend | HTML, CSS, JavaScript |

---




## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/vincelasam/data_mining_project.git
cd data_mining_project
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
python app.py
```

Then open your browser and go to `http://localhost:5000`.

---

## 🔬 ML Pipeline Summary

### Data Loading & Cleaning
- Auto-detects CSV or Excel format
- Standardizes Gender values (`F`/`M`)
- Maps class labels: `N` → Non-Diabetic, `P` → Prediabetic, `Y` → Diabetic
- Groups age into brackets: `<30`, `30–45`, `46–60`, `>60`

### Feature Engineering
- **HDL/LDL Ratio** — lipid health balance
- **Total Cholesterol** — HDL + LDL + VLDL
- **BMI Categories** — WHO clinical thresholds (Underweight / Normal / Overweight / Obese)
- **HbA1c Categories** — ADA thresholds (Normal / Prediabetic / Diabetic)
- **18 Interaction Terms** — Gender × Biomarker and Age × Biomarker for demographic-specific patterns

### Class Imbalance — SMOTE
```
Before: Diabetic 590 | Non-Diabetic 72 | Prediabetic 37
After:  Diabetic 590 | Non-Diabetic 590 | Prediabetic 590
```

### Model — Random Forest Classifier
```
n_estimators = 150   # decision trees
max_depth    = 12    # prevents overfitting
test_size    = 30%   # stratified split
accuracy     = 98.3%
```

---

## 📊 Key Findings

| Finding | Detail |
|---|---|
| Strongest predictor | **HbA1c** — gold-standard for long-term glycemic control |
| Strong secondary signals | **BMI** and **HDL/LDL Ratio** |
| Hardest class to predict | **Prediabetes** — overlaps with both healthy and diabetic ranges |
| Notable insight | Diabetes risk factors behave differently across **gender and age groups** |

---

## 👥 Group Members

| Name |
|---|
| Bombola, Yvan Raphael C. |
| Cruz, Ma. Denise I. |
| Gueco, Mark Oliver L. |
| Lasam, Vince Michael |
| Lizarondo, Sophia |
| Nicolas, John Rich |
| Paredes, Lian Luigi |
| Rimon, Jairus Chrisnie |
| Sanchez, Aaliyah Reign T. |
| Tamares, John Paul |

**Course:** COMP 035: Data Mining — BSCS 3-1, Group 1  
**Institution:** Polytechnic University of the Philippines, College of Computer and Information Sciences

---

## 📚 References

1. Mujumdar, A., & Vaidehi, V. (2022). *Diabetes prediction model using data mining techniques.* Procedia Computer Science, 218. https://www.sciencedirect.com/science/article/pii/S2665917422002392

2. Author(s). (2025). *Performance evaluation of ensemble machine learning techniques for diabetes risk prediction.* https://www.researchgate.net/publication/391579975_Diabetes_Early_Prediction_Using_Machine_Learning_and_Ensemble_Methods

3. Reddy, S. M. L., & Gayathri, A. Y. (2022). *Healthcare monitoring system for diabetic patients using machine learning.* IJRASET, 10(XI). https://doi.org/10.22214/ijraset.2022.47262

4. Saleh, H. M. (2024). *A comprehensive review of data mining techniques for diabetes diagnosis using the Pima Indian Diabetes dataset.* EDRAAK Journal. https://doi.org/10.70470/EDRAAK/2024/006

---

<p align="center">Made with 💙 by Group 1 — PUP BSCS 3-1</p>
