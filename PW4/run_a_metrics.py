import os, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/concrete.csv").drop_duplicates().reset_index(drop=True)
cols = ["cement","slag","ash","water","superplastic","coarse_agg","fine_agg","age"]
X, y = df[cols], (df["strength"] >= 40).astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("KNN sweep:")
for k in [1, 3, 5, 7, 15, 25, 51, 101]:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X_tr, y_tr)
    print(f"  k={k:3d}: train={m.score(X_tr, y_tr):.4f}, test={m.score(X_te, y_te):.4f}")

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9)).fit(X_tr, y_tr)
knn_raw = KNeighborsClassifier(n_neighbors=9).fit(X_tr, y_tr)
print(f"KNN K=7 scaled={knn.score(X_te, y_te):.4f}, raw={knn_raw.score(X_te, y_te):.4f}")

print("Tree sweep:")
for d in [1, 2, 3, 4, 5, 6, 8, None]:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=d, random_state=0).fit(X_tr, y_tr)
    print(f"  depth={str(d):4s}: leaves={t.get_n_leaves():3d}, train={t.score(X_tr, y_tr):.4f}, test={t.score(X_te, y_te):.4f}")

tree = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=0).fit(X_tr, y_tr)
print(export_text(tree, feature_names=cols, max_depth=2))

rows = []
for name, m in [("KNN_scaled", knn), ("DecisionTree", tree)]:
    p = m.predict(X_te)
    tn, fp, fn, tp = confusion_matrix(y_te, p).ravel()
    rows.append({"model": name, "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
                 "accuracy": accuracy_score(y_te, p), "precision": precision_score(y_te, p),
                 "recall": recall_score(y_te, p), "f1": f1_score(y_te, p)})
out = pd.DataFrame(rows)
out.to_csv("results/A_metrics.csv", index=False)
print(out.to_string(index=False))

proba = tree.predict_proba(X_te)[:, 1]
for thr in [0.3, 0.5, 0.7, 0.9]:
    pt = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pt).ravel()
    print(f"thr={thr}: TN={tn} FP={fp} FN={fn} TP={tp} P={precision_score(y_te, pt, zero_division=0):.3f} R={recall_score(y_te, pt, zero_division=0):.3f}")

pi = permutation_importance(tree, X_te, y_te, scoring="f1", n_repeats=20, random_state=0)
for c, imp, std in zip(cols, pi.importances_mean, pi.importances_std):
    print(f"  perm {c:14s}: {imp:+.4f} +/- {std:.4f}")
