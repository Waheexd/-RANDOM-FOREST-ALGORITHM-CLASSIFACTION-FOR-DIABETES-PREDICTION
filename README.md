🩺 Diabetes Classification

This project focuses on predicting diabetes using a machine learning ensemble model.
It follows a structured approach including dataset preprocessing, feature construction, model optimization, explainability, and robustness analysis — implemented using Python (JupyterLab).

📘 Phase 1 – Dataset Selection, Preprocessing & Feature Construction
1. Dataset Selection

Dataset: PIMA Indians Diabetes Dataset

Source: UCI Machine Learning Repository

Justification: The dataset contains sufficient real-world health data (≥1000 samples, ≥10 features) and is widely used for diabetes prediction research.

2. Preprocessing & Feature Construction

Missing Values: Handled using mean/median imputation for numeric attributes.

Outliers: Detected and capped using the IQR method.

Encoding: Applied LabelEncoder and OneHotEncoder where necessary.

Derived Features: Created two new domain-based features to improve model learning.

Multicollinearity Check: Performed using a correlation heatmap and VIF analysis; redundant features were dropped.

Normalization/Standardization: StandardScaler was applied to normalize feature distributions.

🧠 Phase 2 – Ensemble Model Design, Optimization & Explainability
1. Model Design

Used Pipeline to integrate preprocessing and model training steps.

Implemented RandomForestClassifier with hyperparameter tuning using nested cross-validation.

Parameters tuned:

n_estimators: {200, 400, 800}

max_depth: {10, 20, None}

max_features: {"sqrt", "log2"}

min_samples_split: {2, 4, 8}

class_weight: {"balanced", None}

Optimization metrics: Macro-averaged F1-score and ROC-AUC.

Results: Documented in a table showing best parameters, mean CV score, standard deviation, and runtime.

2. Model Explainability

Used Permutation Importance / SHAP for model interpretation.

Global Explanation: Displayed feature importance ranking / SHAP summary plot showing key predictors of diabetes.

Local Explanation: Visualized explanation for a single prediction using SHAP (e.g., waterfall ).

📊 Phase 3 – Evaluation, Robustness & Error Analysis
1. Evaluation Metrics

Calculated on test data:

Accuracy

Precision

Recall

F1-score

ROC-AUC

Visualized results using:

Confusion Matrix

ROC Curve (for both training and testing sets)

2. Robustness Check

Introduced 10% label noise by randomly flipping a portion of target labels.

Retrained the model and recorded metric degradation.

Discussed overfitting, underfitting, and potential bias/fairness issues.

⚙️ Tools & Technologies

Language: Python

Environment: JupyterLab

Libraries: NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, SHAP

🧾 Results Summary

The optimized Random Forest model achieved strong performance across F1-score and ROC-AUC metrics.

SHAP analysis confirmed that Glucose, BMI, and Age are key contributors to diabetes prediction.

Model remained stable even under mild label noise, indicating good robustness.
