import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.inspection import permutation_importance

FEATURES = [
    "cement", "slag", "ash", "water",
    "superplastic", "coarse_agg", "fine_agg", "age",
]


def adjusted_r2(r2, n, p):
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    os.makedirs("results", exist_ok=True)
    df_raw = pd.read_csv("data/concrete.csv")
    dup_count = int(df_raw.duplicated().sum())
    na_count = int(df_raw.isna().sum().sum())
    df = df_raw.drop_duplicates().reset_index(drop=True)
    print(f"A2: raw={df_raw.shape}, dups={dup_count}, na={na_count}, clean={df.shape}")
    print(df.describe().T[["min", "mean", "std", "max"]].to_string())

    X, y = df[FEATURES], df["strength"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].scatter(df["cement"], df["strength"], alpha=0.45, s=18)
    axes[0].set_xlabel("cement (kg/m^3)"); axes[0].set_ylabel("strength (MPa)")
    axes[1].scatter(df["age"], df["strength"], alpha=0.45, s=18)
    axes[1].set_xscale("log"); axes[1].set_xlabel("age (days, log)"); axes[1].set_ylabel("strength (MPa)")
    plt.tight_layout(); plt.savefig("results/A2_eda.png", dpi=150); plt.close()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"A3: train={X_train.shape}, test={X_test.shape}")

    lin = LinearRegression().fit(X_train, y_train)
    ptr, pte = lin.predict(X_train), lin.predict(X_test)
    n_tr, p_lin = X_train.shape
    r2_tr = r2_score(y_train, ptr)
    print(f"A4: intercept={lin.intercept_:.4f}")
    for c, b in zip(FEATURES, lin.coef_):
        print(f"  {c:14s}: {b:+.6f}")
    print("A4 metrics:", round(rmse(y_train, ptr), 3), round(rmse(y_test, pte), 3),
          round(mean_absolute_error(y_test, pte), 3), round(r2_tr, 4),
          round(adjusted_r2(r2_tr, n_tr, p_lin), 4), round(r2_score(y_test, pte), 4))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.scatter(X_test["age"], y_test - pte, alpha=0.55, s=22)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xscale("log"); ax.set_xlabel("age (days, log)"); ax.set_ylabel("residual (MPa)")
    plt.tight_layout(); plt.savefig("results/A4_residuals_age.png", dpi=150); plt.close()

    poly_rows = []
    for deg in [1, 2, 3, 4]:
        pipe = make_pipeline(PolynomialFeatures(degree=deg, include_bias=False), StandardScaler(), LinearRegression())
        pipe.fit(X_train, y_train)
        p_deg = pipe[0].n_output_features_
        r_tr, r_te = pipe.predict(X_train), pipe.predict(X_test)
        r2t = r2_score(y_train, r_tr)
        poly_rows.append((deg, p_deg, rmse(y_train, r_tr), rmse(y_test, r_te), r2t, adjusted_r2(r2t, n_tr, p_deg), r2_score(y_test, r_te)))
    print("A5 poly:\n", pd.DataFrame(poly_rows, columns=["deg","p","tr_rmse","te_rmse","tr_r2","tr_adj_r2","te_r2"]).to_string(index=False))
