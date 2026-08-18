"""
step2_train_model.py
────────────────────
Loads processed NumPy arrays, applies SMOTE, trains 3 models,
picks the best by AUPRC, generates SHAP explanations, exports
all results as JSON for the dashboard.

Run:  python step2_train_model.py

Out:
    models/best_model.pkl
    outputs/results.json
    outputs/shap_values.json
    outputs/shap_summary.png
    outputs/shap_beeswarm.png
    outputs/shap_waterfall.png
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve
)

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap


# ─────────────────────────────────────────────────────────────────────────────
# Create required directories
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Load processed data
# ─────────────────────────────────────────────────────────────────────────────

print("Loading processed data...")

X_all = np.load("data/X_processed.npy")
y_all = np.load("data/y_processed.npy")

with open("data/feature_names.json") as f:
    feature_names = json.load(f)

X_df = pd.DataFrame(X_all, columns=feature_names)

print(f"   X shape : {X_all.shape}")
print(f"   Fraud   : {y_all.sum():,}  ({y_all.mean() * 100:.4f}%)")
print(f"   Legit   : {(y_all == 0).sum():,}")


# ─────────────────────────────────────────────────────────────────────────────
# Stratified Train / Test Split
# ─────────────────────────────────────────────────────────────────────────────

print("\nSplitting data (80/20 stratified)...")

X_train, X_test, y_train, y_test = train_test_split(
    X_df,
    y_all,
    test_size=0.2,
    random_state=42,
    stratify=y_all
)

print(
    f"   Train fraud: {y_train.sum():,}  |  "
    f"Test fraud: {y_test.sum():,}"
)


# ─────────────────────────────────────────────────────────────────────────────
# SMOTE
# ─────────────────────────────────────────────────────────────────────────────

print("\nApplying SMOTE to training set only...")

smote = SMOTE(
    random_state=42,
    k_neighbors=5
)

X_res, y_res = smote.fit_resample(
    X_train,
    y_train
)

print(
    f"   Before SMOTE → fraud: {y_train.sum():,} | "
    f"legit: {(y_train == 0).sum():,}"
)

print(
    f"   After  SMOTE → fraud: {(y_res == 1).sum():,} | "
    f"legit: {(y_res == 0).sum():,}"
)


# ─────────────────────────────────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────────────────────────────────

neg_pos_ratio = int(
    (y_all == 0).sum() / y_all.sum()
)

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        scale_pos_weight=neg_pos_ratio,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=42,
        verbosity=0
    )
}


# ─────────────────────────────────────────────────────────────────────────────
# Train & Evaluate
# ─────────────────────────────────────────────────────────────────────────────

results = {}
best_model = None
best_auprc = 0.0

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(
        X_res,
        y_res
    )

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(
        y_test,
        y_proba
    )

    auprc = average_precision_score(
        y_test,
        y_proba
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    ).tolist()

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    fpr, tpr, _ = roc_curve(
        y_test,
        y_proba
    )

    prec, rec, _ = precision_recall_curve(
        y_test,
        y_proba
    )

    step = max(
        1,
        len(fpr) // 100
    )

    results[name] = {

        "roc_auc": round(
            float(roc_auc),
            4
        ),

        "auprc": round(
            float(auprc),
            4
        ),

        "confusion_matrix": cm,

        "precision": round(
            float(report["1"]["precision"]),
            4
        ),

        "recall": round(
            float(report["1"]["recall"]),
            4
        ),

        "f1": round(
            float(report["1"]["f1-score"]),
            4
        ),

        "roc_curve": {

            "fpr": [
                round(v, 4)
                for v in fpr[::step].tolist()
            ],

            "tpr": [
                round(v, 4)
                for v in tpr[::step].tolist()
            ]
        },

        "pr_curve": {

            "precision": [
                round(v, 4)
                for v in prec[::step].tolist()
            ],

            "recall": [
                round(v, 4)
                for v in rec[::step].tolist()
            ]
        }
    }

    print(
        f"   ROC-AUC : {roc_auc:.4f}"
    )

    print(
        f"   AUPRC   : {auprc:.4f}"
    )

    print(
        f"   Precision (fraud): "
        f"{report['1']['precision']:.4f}"
    )

    print(
        f"   Recall (fraud): "
        f"{report['1']['recall']:.4f}"
    )

    print(
        f"   F1 (fraud): "
        f"{report['1']['f1-score']:.4f}"
    )

    if auprc > best_auprc:

        best_auprc = auprc

        best_model = (
            name,
            model
        )


# ─────────────────────────────────────────────────────────────────────────────
# Save best model
# ─────────────────────────────────────────────────────────────────────────────

print(
    f"\nBest model: "
    f"{best_model[0]} "
    f"(AUPRC={best_auprc:.4f})"
)

joblib.dump(
    best_model[1],
    "models/best_model.pkl"
)

print(
    "   Saved: models/best_model.pkl"
)


# ─────────────────────────────────────────────────────────────────────────────
# Feature importance
# ─────────────────────────────────────────────────────────────────────────────

best_est = best_model[1]

fi_dict = {}

if hasattr(
    best_est,
    "feature_importances_"
):

    fi = pd.Series(
        best_est.feature_importances_,
        index=feature_names
    )

    fi_dict = {
        k: round(float(v), 6)
        for k, v in fi.nlargest(15).items()
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset statistics
# ─────────────────────────────────────────────────────────────────────────────

stats = {

    "total_records": int(
        len(y_all)
    ),

    "total_features": int(
        len(feature_names)
    ),

    "fraud_count": int(
        y_all.sum()
    ),

    "legit_count": int(
        (y_all == 0).sum()
    ),

    "fraud_pct": round(
        float(y_all.mean() * 100),
        4
    ),

    "dataset_size_mb": 150.83,

    "smote_train_fraud": int(
        (y_res == 1).sum()
    ),

    "smote_train_legit": int(
        (y_res == 0).sum()
    )
}


output = {

    "stats": stats,

    "models": results,

    "best_model": best_model[0],

    "top_features": fi_dict
}


with open(
    "outputs/results.json",
    "w"
) as f:

    json.dump(
        output,
        f,
        indent=2
    )

print(
    "\nSaved: outputs/results.json"
)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Explainability
# ─────────────────────────────────────────────────────────────────────────────

print(
    "\nComputing SHAP values (may take 1–2 min)..."
)

# TreeExplainer works with the tree-based best model.
# If XGBoost or Random Forest wins, this will work.
explainer = shap.TreeExplainer(
    best_est
)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP sample for summary and beeswarm
# ─────────────────────────────────────────────────────────────────────────────

# Use 500 samples only for the expensive global plots.
X_shap = X_test.iloc[:500]

shap_values = explainer.shap_values(
    X_shap
)


# Handle SHAP returning a list for some classifiers.
if isinstance(
    shap_values,
    list
):

    shap_values = shap_values[1]


shap_values = np.asarray(
    shap_values
)

print(
    f"   SHAP values shape: "
    f"{shap_values.shape}"
)


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Summary
# ─────────────────────────────────────────────────────────────────────────────

print(
    "   Plotting SHAP summary (bar)..."
)

plt.figure(
    figsize=(10, 6)
)

shap.summary_plot(
    shap_values,
    X_shap,
    feature_names=feature_names,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/shap_summary.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Beeswarm
# ─────────────────────────────────────────────────────────────────────────────

print(
    "   Plotting SHAP beeswarm..."
)

plt.figure(
    figsize=(10, 6)
)

shap.summary_plot(
    shap_values,
    X_shap,
    feature_names=feature_names,
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/shap_beeswarm.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# SHAP Waterfall
# ─────────────────────────────────────────────────────────────────────────────

print(
    "   Plotting SHAP waterfall "
    "(fraud transaction)..."
)

# IMPORTANT:
# Search the ENTIRE test set for fraud.
# Do NOT limit this search to X_shap[:500].
y_test_array = np.asarray(y_test)

fraud_indices = np.where(
    y_test_array == 1
)[0]


if len(fraud_indices) > 0:

    # Select first fraud transaction
    idx = int(
        fraud_indices[0]
    )

    # Get the actual fraud row from the complete X_test
    single = X_test.iloc[[idx]]

    print(
        f"   Selected fraud transaction "
        f"at test index: {idx}"
    )

    # Calculate SHAP values for this transaction
    sv_single = explainer.shap_values(
        single
    )

    # Handle list output
    if isinstance(
        sv_single,
        list
    ):

        sv_single = sv_single[1]

    sv_single = np.asarray(
        sv_single
    )

    # Convert (1, features) → (features,)
    if sv_single.ndim == 2:

        sv_single = sv_single[0]


    # ─────────────────────────────────────────────────────────────────────────
    # Get expected/base value
    # ─────────────────────────────────────────────────────────────────────────

    expected_value = explainer.expected_value

    if isinstance(
        expected_value,
        (list, np.ndarray)
    ):

        expected_value = np.asarray(
            expected_value
        ).flatten()

        # For binary classifiers use the positive/fraud class
        expected_value = expected_value[-1]

    expected_value = float(
        expected_value
    )


    # ─────────────────────────────────────────────────────────────────────────
    # Build SHAP Explanation
    # ─────────────────────────────────────────────────────────────────────────

    explanation = shap.Explanation(

        values=sv_single,

        base_values=expected_value,

        data=single.iloc[0].values,

        feature_names=feature_names
    )


    # ─────────────────────────────────────────────────────────────────────────
    # Generate waterfall
    # ─────────────────────────────────────────────────────────────────────────

    plt.figure(
        figsize=(10, 7)
    )

    shap.waterfall_plot(
        explanation,
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/shap_waterfall.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "   Saved: outputs/shap_waterfall.png"
    )

else:

    print(
        "   ERROR: No fraud transaction "
        "found in test set."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Export mean absolute SHAP values
# ─────────────────────────────────────────────────────────────────────────────

mean_shap = pd.DataFrame({

    "feature": feature_names,

    "shap_value": np.abs(
        shap_values
    ).mean(axis=0)

}).sort_values(
    "shap_value",
    ascending=False
).head(15)


shap_export = mean_shap.to_dict(
    orient="records"
)


for row in shap_export:

    row["shap_value"] = round(
        float(row["shap_value"]),
        6
    )


with open(
    "outputs/shap_values.json",
    "w"
) as f:

    json.dump(
        shap_export,
        f,
        indent=2
    )


# ─────────────────────────────────────────────────────────────────────────────
# Final output
# ─────────────────────────────────────────────────────────────────────────────

print("\nSHAP files saved:")

print(
    "   outputs/shap_summary.png"
)

print(
    "   outputs/shap_beeswarm.png"
)

print(
    "   outputs/shap_waterfall.png"
)

print(
    "   outputs/shap_values.json"
)

print(
    "\nTraining pipeline complete!"
)