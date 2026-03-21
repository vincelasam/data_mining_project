"""
DiabetesModel
=============
Handles:
  1. Data loading & cleaning   (mirrors the notebook pipeline)
  2. Feature engineering
  3. Model training            (Random Forest with SMOTE – best notebook result)
  4. Prediction for a new user
  5. Graph generation          (user-vs-dataset comparison + overview charts)
"""

import os
import io
import base64
import uuid
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ── Colour palette (matches common medical dashboard aesthetics) ─────────────
PALETTE = {
    "Diabetic":     "#E74C3C",
    "Prediabetic":  "#F39C12",
    "Non-diabetic": "#27AE60",
}
sns.set_theme(style="whitegrid", palette="muted")

GRAPH_DIR = os.path.join(os.path.dirname(__file__), "..", "static", "graphs")
os.makedirs(GRAPH_DIR, exist_ok=True)


def _save_fig(fig, name: str) -> str:
    """Save a matplotlib figure and return a URL path usable by Flask."""
    filename = f"{name}_{uuid.uuid4().hex[:8]}.png"
    filepath = os.path.join(GRAPH_DIR, filename)
    fig.savefig(filepath, bbox_inches="tight", dpi=110)
    plt.close(fig)
    return f"/static/graphs/{filename}"


class DiabetesModel:
    # ── Public feature names expected from the frontend form ────────────────
    INPUT_FIELDS = [
        "AGE", "Gender",
        "Urea", "Creatinine", "HbA1c", "Cholesterol",
        "Triglycerides", "HDL", "LDL", "VLDL", "BMI",
    ]

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: pd.DataFrame = None          # cleaned dataset
        self.model: RandomForestClassifier = None
        self.scaler: StandardScaler = StandardScaler()
        self.le_diabetes: LabelEncoder = LabelEncoder()
        self.le_gender: LabelEncoder = LabelEncoder()
        self.le_age: LabelEncoder = LabelEncoder()
        self.le_bmi: LabelEncoder = LabelEncoder()
        self.le_hba1c: LabelEncoder = LabelEncoder()
        self.feature_columns: list = []
        self.accuracy: float = 0.0
        self.class_report: dict = {}
        self.feature_importances: dict = {}

    # ────────────────────────────────────────────────────────────────────────
    # 1. DATA PIPELINE
    # ────────────────────────────────────────────────────────────────────────

    def _load_and_clean(self) -> pd.DataFrame:
        try:
            ext = os.path.splitext(self.csv_path)[1].lower()
            if ext in (".xlsx", ".xls"):
                df = pd.read_excel(self.csv_path)
            else:
                df = pd.read_csv(self.csv_path)
        except ValueError:
            # File is actually CSV despite the extension
            df = pd.read_csv(self.csv_path)

        # Drop irrelevant ID columns if present
        df.drop(columns=[c for c in ["ID", "No_Pation"] if c in df.columns],
                inplace=True)

        # Standardise Gender
        df["Gender"] = df["Gender"].astype(str).str.strip().str.upper()
        df = df[df["Gender"].isin(["M", "F"])]

        # Rename columns to match notebook
        rename_map = {
            "Cr":    "Creatinine",
            "HbA1c": "HbA1c (%)",
            "Chol":  "Cholesterol",
            "TG":    "Triglycerides",
            "HDL":   "HDL (Good)",
            "LDL":   "LDL (Bad)",
            "CLASS": "Diabetes Status",
        }
        df.rename(columns=rename_map, inplace=True)

        # Standardise Diabetes Status
        df["Diabetes Status"] = (
            df["Diabetes Status"].astype(str).str.strip().str.upper()
            .replace({"N": "Non-diabetic", "P": "Prediabetic", "Y": "Diabetic"})
        )
        df = df[df["Diabetes Status"].isin(["Non-diabetic", "Prediabetic", "Diabetic"])]

        # Age brackets
        age_bins   = [0, 29, 45, 60, float("inf")]
        age_labels = ["<30", "30–45", "46–60", ">60"]
        df["Age Bracket"] = pd.cut(df["AGE"], bins=age_bins,
                                   labels=age_labels, right=True)
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["HDL_LDL_Ratio"]    = df["HDL (Good)"] / df["LDL (Bad)"].replace(0, np.nan)
        df["Total_Cholesterol"] = df["HDL (Good)"] + df["LDL (Bad)"] + df["VLDL"]

        df["BMI_Category"] = pd.cut(
            df["BMI"], bins=[0, 18.5, 25, 30, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese"]
        )
        df["HbA1c_Category"] = pd.cut(
            df["HbA1c (%)"], bins=[0, 5.7, 6.4, 100],
            labels=["Normal", "Prediabetic", "Diabetic"]
        )
        return df

    def _encode_and_build_features(self, df: pd.DataFrame):
        df = df.copy()
        df["Gender_encoded"]       = self.le_gender.fit_transform(df["Gender"])
        df["Age_Bracket_encoded"]  = self.le_age.fit_transform(df["Age Bracket"].astype(str))
        df["Diabetes_encoded"]     = self.le_diabetes.fit_transform(df["Diabetes Status"])
        df["BMI_Category_encoded"] = self.le_bmi.fit_transform(df["BMI_Category"].astype(str))
        df["HbA1c_Category_encoded"] = self.le_hba1c.fit_transform(df["HbA1c_Category"].astype(str))

        # Interaction terms (same as notebook)
        for base, col in [
            ("Gender", "Gender_encoded"), ("Age", "Age_Bracket_encoded")
        ]:
            for bio in ["HbA1c (%)", "BMI", "HDL (Good)", "Urea", "Creatinine",
                        "Cholesterol", "Triglycerides", "LDL (Bad)", "VLDL"]:
                short = bio.replace(" ", "").replace("(%)", "").replace("(Good)", "").replace("(Bad)", "")
                df[f"{base}_{short}"] = df[col] * df[bio]

        feature_columns = [
            "AGE", "Urea", "Creatinine", "HbA1c (%)", "Cholesterol", "Triglycerides",
            "HDL (Good)", "LDL (Bad)", "VLDL", "BMI",
            "Gender_encoded", "Age_Bracket_encoded",
            "Gender_HbA1c(%)", "Gender_BMI", "Gender_HDL(Good)", "Gender_Urea",
            "Gender_Creatinine", "Gender_Cholesterol", "Gender_Triglycerides",
            "Gender_LDL(Bad)", "Gender_VLDL",
            "Age_HbA1c(%)", "Age_BMI", "Age_HDL(Good)", "Age_Urea",
            "Age_Creatinine", "Age_Cholesterol", "Age_Triglycerides",
            "Age_LDL(Bad)", "Age_VLDL",
            "HDL_LDL_Ratio", "Total_Cholesterol",
            "BMI_Category_encoded", "HbA1c_Category_encoded",
        ]
        # Keep only columns that were actually created
        feature_columns = [c for c in feature_columns if c in df.columns]
        return df, feature_columns

    # ────────────────────────────────────────────────────────────────────────
    # 2. TRAINING
    # ────────────────────────────────────────────────────────────────────────

    def load_and_train(self):
        print("[DiabetesModel] Loading dataset …")
        self.df = self._load_and_clean()
        self.df = self._engineer_features(self.df)
        df_ml, self.feature_columns = self._encode_and_build_features(self.df)

        X = df_ml[self.feature_columns].dropna()
        y = df_ml.loc[X.index, "Diabetes_encoded"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        smote = SMOTE(random_state=42)
        X_res, y_res = smote.fit_resample(X_train, y_train)

        self.model = RandomForestClassifier(
            n_estimators=150, random_state=42, max_depth=12,
            min_samples_split=5
        )
        self.model.fit(X_res, y_res)

        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.class_report = classification_report(
            y_test, y_pred,
            target_names=self.le_diabetes.classes_,
            output_dict=True
        )
        fi = pd.Series(self.model.feature_importances_, index=self.feature_columns)
        self.feature_importances = fi.sort_values(ascending=False).head(10).to_dict()

        print(f"[DiabetesModel] Training complete – Accuracy: {self.accuracy:.3f}")

    # ────────────────────────────────────────────────────────────────────────
    # 3. PREDICTION + GRAPH GENERATION
    # ────────────────────────────────────────────────────────────────────────

    def _build_user_row(self, data: dict) -> pd.DataFrame:
        """Convert raw form data into a single-row DataFrame matching df columns."""
        gender_raw = str(data.get("Gender", "M")).strip().upper()
        age        = float(data["AGE"])

        age_bins   = [0, 29, 45, 60, float("inf")]
        age_labels = ["<30", "30–45", "46–60", ">60"]
        age_bracket = pd.cut([age], bins=age_bins, labels=age_labels, right=True)[0]

        hba1c = float(data["HbA1c"])
        bmi   = float(data["BMI"])
        hdl   = float(data["HDL"])
        ldl   = float(data["LDL"])
        vldl  = float(data["VLDL"])

        bmi_cat  = ("Underweight" if bmi < 18.5 else
                    "Normal"      if bmi < 25   else
                    "Overweight"  if bmi < 30   else "Obese")
        hba1c_cat = ("Normal"      if hba1c < 5.7 else
                     "Prediabetic" if hba1c < 6.4 else "Diabetic")

        row = {
            "AGE":           age,
            "Gender":        gender_raw,
            "Urea":          float(data["Urea"]),
            "Creatinine":    float(data["Creatinine"]),
            "HbA1c (%)":     hba1c,
            "Cholesterol":   float(data["Cholesterol"]),
            "Triglycerides": float(data["Triglycerides"]),
            "HDL (Good)":    hdl,
            "LDL (Bad)":     ldl,
            "VLDL":          vldl,
            "BMI":           bmi,
            "Age Bracket":   age_bracket,
            "HDL_LDL_Ratio": hdl / ldl if ldl else np.nan,
            "Total_Cholesterol": hdl + ldl + vldl,
            "BMI_Category":  bmi_cat,
            "HbA1c_Category": hba1c_cat,
        }
        return pd.DataFrame([row])

    def _encode_user_row(self, user_df: pd.DataFrame) -> pd.DataFrame:
        """Apply already-fitted encoders to a single user row."""
        user_df = user_df.copy()

        def safe_transform(le, val):
            if val in le.classes_:
                return le.transform([val])[0]
            return 0

        user_df["Gender_encoded"]        = safe_transform(self.le_gender,  user_df["Gender"].iloc[0])
        user_df["Age_Bracket_encoded"]   = safe_transform(self.le_age,     str(user_df["Age Bracket"].iloc[0]))
        user_df["BMI_Category_encoded"]  = safe_transform(self.le_bmi,     user_df["BMI_Category"].iloc[0])
        user_df["HbA1c_Category_encoded"]= safe_transform(self.le_hba1c,   user_df["HbA1c_Category"].iloc[0])

        g_enc = user_df["Gender_encoded"].iloc[0]
        a_enc = user_df["Age_Bracket_encoded"].iloc[0]

        bio_map = {
            "HbA1c (%)": "HbA1c(%)",
            "BMI":       "BMI",
            "HDL (Good)":"HDL(Good)",
            "Urea":      "Urea",
            "Creatinine":"Creatinine",
            "Cholesterol":"Cholesterol",
            "Triglycerides":"Triglycerides",
            "LDL (Bad)": "LDL(Bad)",
            "VLDL":      "VLDL",
        }
        for bio_col, short in bio_map.items():
            val = user_df[bio_col].iloc[0]
            user_df[f"Gender_{short}"] = g_enc * val
            user_df[f"Age_{short}"]    = a_enc * val

        # Fill missing feature columns with 0
        for col in self.feature_columns:
            if col not in user_df.columns:
                user_df[col] = 0

        return user_df[self.feature_columns].fillna(0)

    def predict_and_visualize(self, data: dict) -> dict:
        user_df  = self._build_user_row(data)
        user_enc = self._encode_user_row(user_df)

        proba  = self.model.predict_proba(user_enc)[0]
        pred_idx = int(np.argmax(proba))
        pred_class = self.le_diabetes.inverse_transform([pred_idx])[0]
        prob_dict  = {
            cls: round(float(p) * 100, 1)
            for cls, p in zip(self.le_diabetes.classes_, proba)
        }

        graphs = {
            "probability_gauge":    self._graph_probability_bar(prob_dict, pred_class),
            "user_vs_dataset":      self._graph_user_vs_dataset(user_df),
            "feature_distribution": self._graph_feature_distributions(user_df),
            "correlation_heatmap":  self._graph_correlation_heatmap(),
            "bmi_hba1c_scatter":    self._graph_bmi_hba1c_scatter(user_df),
            "age_distribution":     self._graph_diabetes_by_age(user_df),
        }

        return {
            "prediction":   pred_class,
            "probabilities": prob_dict,
            "model_accuracy": round(self.accuracy * 100, 1),
            "graphs":         graphs,
            "user_data": {
                "bmi_category":   user_df["BMI_Category"].iloc[0],
                "hba1c_category": user_df["HbA1c_Category"].iloc[0],
                "age_bracket":    str(user_df["Age Bracket"].iloc[0]),
            }
        }

    # ────────────────────────────────────────────────────────────────────────
    # 4. GRAPH GENERATORS
    # ────────────────────────────────────────────────────────────────────────

    def _graph_probability_bar(self, prob_dict: dict, pred_class: str) -> str:
        classes = list(prob_dict.keys())
        values  = [prob_dict[c] for c in classes]
        colors  = [PALETTE.get(c, "#95A5A6") for c in classes]

        fig, ax = plt.subplots(figsize=(7, 3.5))
        bars = ax.barh(classes, values, color=colors, edgecolor="white", height=0.55)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Probability (%)", fontsize=11)
        ax.set_title("Predicted Diabetes Risk Probabilities", fontsize=13, fontweight="bold")
        for bar, val in zip(bars, values):
            ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")
        ax.axvline(50, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        fig.tight_layout()
        return _save_fig(fig, "prob_bar")

    def _graph_user_vs_dataset(self, user_df: pd.DataFrame) -> str:
        biomarkers = {
            "HbA1c (%)":     "HbA1c (%)",
            "BMI":           "BMI",
            "HDL (Good)":    "HDL (Good)",
            "LDL (Bad)":     "LDL (Bad)",
            "Cholesterol":   "Cholesterol",
            "Triglycerides": "Triglycerides",
        }
        n = len(biomarkers)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        fig.suptitle("Your Values vs. Dataset Distribution by Diabetes Status",
                     fontsize=13, fontweight="bold")

        for ax, (col, label) in zip(axes.flatten(), biomarkers.items()):
            if col not in self.df.columns:
                ax.set_visible(False)
                continue
            for status, color in PALETTE.items():
                subset = self.df[self.df["Diabetes Status"] == status][col].dropna()
                ax.hist(subset, bins=20, alpha=0.55, color=color,
                        label=status, density=True)

            user_val = float(user_df[col].iloc[0])
            ax.axvline(user_val, color="black", linewidth=2.2, linestyle="--",
                       label=f"You: {user_val:.1f}")
            ax.set_title(label, fontsize=10, fontweight="bold")
            ax.set_xlabel(label, fontsize=9)
            ax.set_ylabel("Density", fontsize=9)
            ax.legend(fontsize=7)

        fig.tight_layout()
        return _save_fig(fig, "user_vs_dataset")

    def _graph_feature_distributions(self, user_df: pd.DataFrame) -> str:
        """Radar / Spider chart comparing user values against group medians."""
        biomarkers = ["HbA1c (%)", "BMI", "HDL (Good)", "LDL (Bad)",
                      "Cholesterol", "Triglycerides", "Urea", "Creatinine"]
        biomarkers = [b for b in biomarkers if b in self.df.columns]

        medians = {}
        for status in ["Non-diabetic", "Prediabetic", "Diabetic"]:
            medians[status] = self.df[self.df["Diabetes Status"] == status][biomarkers].median().values

        user_vals = np.array([float(user_df[b].iloc[0]) for b in biomarkers])

        # Normalise everything to [0,1] across all groups + user
        all_vals = np.vstack([v for v in medians.values()] + [user_vals])
        vmin, vmax = all_vals.min(axis=0), all_vals.max(axis=0)
        vrange = np.where(vmax - vmin == 0, 1, vmax - vmin)

        norm = lambda v: (v - vmin) / vrange

        angles = np.linspace(0, 2 * np.pi, len(biomarkers), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
        ax.set_title("Biomarker Radar: You vs. Group Medians",
                     fontsize=12, fontweight="bold", pad=20)

        for status, color in PALETTE.items():
            vals = norm(medians[status]).tolist(); vals += vals[:1]
            ax.plot(angles, vals, color=color, linewidth=1.5, label=status)
            ax.fill(angles, vals, color=color, alpha=0.12)

        u_norm = norm(user_vals).tolist(); u_norm += u_norm[:1]
        ax.plot(angles, u_norm, color="black", linewidth=2.5,
                linestyle="--", label="You")
        ax.fill(angles, u_norm, color="black", alpha=0.08)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([b.replace(" (%)", "").replace(" (Good)", "")
                            .replace(" (Bad)", "") for b in biomarkers], fontsize=9)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
        fig.tight_layout()
        return _save_fig(fig, "radar")

    def _graph_correlation_heatmap(self) -> str:
        cols = ["AGE", "Urea", "Creatinine", "HbA1c (%)", "Cholesterol",
                "Triglycerides", "HDL (Good)", "LDL (Bad)", "VLDL", "BMI"]
        cols = [c for c in cols if c in self.df.columns]

        df_c = self.df[cols].copy()
        corr = df_c.corr()

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, ax=ax, annot_kws={"size": 8},
                    linewidths=0.5, square=True)
        ax.set_title("Feature Correlation Heatmap (Dataset)", fontsize=12, fontweight="bold")
        fig.tight_layout()
        return _save_fig(fig, "heatmap")

    def _graph_bmi_hba1c_scatter(self, user_df: pd.DataFrame) -> str:
        fig, ax = plt.subplots(figsize=(8, 5))
        for status, color in PALETTE.items():
            subset = self.df[self.df["Diabetes Status"] == status]
            ax.scatter(subset["BMI"], subset["HbA1c (%)"],
                       alpha=0.35, s=18, color=color, label=status)

        user_bmi   = float(user_df["BMI"].iloc[0])
        user_hba1c = float(user_df["HbA1c (%)"].iloc[0])
        ax.scatter(user_bmi, user_hba1c, color="black", s=160,
                   zorder=5, marker="*", label="You")
        ax.annotate("  You", (user_bmi, user_hba1c),
                    fontsize=10, fontweight="bold")
        ax.set_xlabel("BMI", fontsize=11)
        ax.set_ylabel("HbA1c (%)", fontsize=11)
        ax.set_title("BMI vs HbA1c — Your Position in the Dataset",
                     fontsize=12, fontweight="bold")
        ax.legend(fontsize=9)
        fig.tight_layout()
        return _save_fig(fig, "scatter_bmi_hba1c")

    def _graph_diabetes_by_age(self, user_df: pd.DataFrame) -> str:
        counts = (self.df.groupby(["Age Bracket", "Diabetes Status"])
                  .size().reset_index(name="Count"))

        fig, ax = plt.subplots(figsize=(9, 5))
        age_order = ["<30", "30–45", "46–60", ">60"]
        status_order = ["Non-diabetic", "Prediabetic", "Diabetic"]
        pivot = counts.pivot_table(index="Age Bracket", columns="Diabetes Status",
                                   values="Count", fill_value=0)
        pivot = pivot.reindex(index=age_order, columns=status_order, fill_value=0)

        pivot.plot(kind="bar", ax=ax, color=[PALETTE[s] for s in status_order],
                   edgecolor="white", width=0.7)

        # Highlight user's age bracket
        user_bracket = str(user_df["Age Bracket"].iloc[0])
        if user_bracket in age_order:
            idx = age_order.index(user_bracket)
            ax.get_xticklabels()   # force render
            ax.axvspan(idx - 0.42, idx + 0.42, color="gold", alpha=0.25,
                       label=f"Your bracket ({user_bracket})")

        ax.set_title("Diabetes Status Distribution by Age Bracket",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Age Bracket", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        ax.legend(fontsize=9)
        fig.tight_layout()
        return _save_fig(fig, "age_dist")

    # ────────────────────────────────────────────────────────────────────────
    # 5. DATASET STATISTICS (for /dataset-stats endpoint)
    # ────────────────────────────────────────────────────────────────────────

    def get_dataset_stats(self) -> dict:
        df = self.df
        status_counts = df["Diabetes Status"].value_counts().to_dict()
        gender_counts = df["Gender"].value_counts().to_dict()

        biomarkers = ["HbA1c (%)", "BMI", "HDL (Good)", "LDL (Bad)",
                      "Cholesterol", "Triglycerides", "Urea", "Creatinine"]
        biomarkers = [b for b in biomarkers if b in df.columns]

        means_by_status = {}
        for status in ["Non-diabetic", "Prediabetic", "Diabetic"]:
            sub = df[df["Diabetes Status"] == status]
            means_by_status[status] = {
                b: round(float(sub[b].mean()), 2) for b in biomarkers
            }

        return {
            "total_samples":   len(df),
            "status_counts":   status_counts,
            "gender_counts":   gender_counts,
            "means_by_status": means_by_status,
            "model_accuracy":  round(self.accuracy * 100, 1),
            "top_features":    {k: round(v, 4) for k, v in self.feature_importances.items()},
            "class_report":    self.class_report,
        }
