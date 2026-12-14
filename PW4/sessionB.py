import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)
wine = load_wine(as_frame=True)
X, y = wine.data, wine.target

print("=== B1: DESCRIBE ===")
print(X.describe().T[["min", "mean", "std", "max"]].to_string())

pca_raw = PCA().fit(X)
print("\n=== B2: RAW PCA PC1 ===")
print("ratio:", round(float(pca_raw.explained_variance_ratio_[0]), 4))
print(pd.Series(pca_raw.components_[0], index=X.columns).sort_values(key=abs, ascending=False).to_string())

scaler = StandardScaler()
Z = scaler.fit_transform(X)
pca_sc = PCA().fit(Z)
evr = pca_sc.explained_variance_ratio_
cum = np.cumsum(evr)
print("\n=== B3: SCALED PCA ===")
print(pd.DataFrame({"PC": np.arange(1, len(evr)+1), "evr": evr, "cum": cum}).to_string(index=False))
print("n for 90%:", int(np.argmax(cum >= 0.90) + 1), "PC1+PC2:", round(float(cum[1]), 4))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(np.arange(1, len(evr)+1), evr, alpha=0.7, label="EVR")
ax.plot(np.arange(1, len(evr)+1), cum, marker="o", color="red", label="Cumulative")
ax.axhline(0.9, color="green", linestyle="--", label="0.90")
ax.set_xlabel("PC"); ax.legend(); plt.tight_layout()
plt.savefig("results/B3_scree.png", dpi=150); plt.close()

scores = pca_sc.transform(Z)
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(scores[:, 0], scores[:, 1], s=25, alpha=0.8)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); plt.tight_layout()
plt.savefig("results/B3_pca_raw_scatter.png", dpi=150); plt.close()

inertias_rs = [KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=rs).fit(Z).inertia_ for rs in range(8)]
print("\n=== B4a: n_init=1 inertias (rs=0..7) ===", [round(v, 2) for v in inertias_rs])

inertias_k = [KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0).fit(Z).inertia_ for k in range(1, 11)]
print("=== B4b: k=1..10 inertias ===", [round(v, 2) for v in inertias_k])

km3 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(Z)
centers = pd.DataFrame(scaler.inverse_transform(km3.cluster_centers_), columns=X.columns)
print("\n=== B5: SIZES & CENTERS ===")
print("sizes:", np.bincount(km3.labels_))
print(centers.T.to_string())

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(scores[:, 0], scores[:, 1], c=km3.labels_, cmap="tab10", s=25, alpha=0.85)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); plt.tight_layout()
plt.savefig("results/B5_pca_clusters.png", dpi=150); plt.close()

def agree(labels):
    ct = pd.crosstab(y, labels)
    return ct, float(ct.max(axis=0).sum() / len(y))

ct_sc, a_sc = agree(km3.labels_)
lbl_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit_predict(X)
ct_raw, a_raw = agree(lbl_raw)
lbl_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit_predict(scores[:, :2])
ct_pc2, a_pc2 = agree(lbl_pc2)

print("\n=== B6: CROSSTABS & AGREEMENT ===")
print("Scaled:\n", ct_sc)
print("Raw:\n", ct_raw)
print("PC2:\n", ct_pc2)
agr_df = pd.DataFrame([
    {"version": "scaled_all", "agreement": a_sc},
    {"version": "raw_unscaled", "agreement": a_raw},
    {"version": "scaled_PC1_PC2", "agreement": a_pc2},
])
agr_df.to_csv("results/B_agreement.csv", index=False)
print(agr_df.to_string(index=False))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
m1 = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr, ytr)
m2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)).fit(Xtr, ytr)
print(f"\n=== BONUS: KNN(5) acc === scaled={m1.score(Xte, yte):.4f}, pca2={m2.score(Xte, yte):.4f}")
