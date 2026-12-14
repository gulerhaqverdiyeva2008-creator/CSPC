# PW4 — Supervised and Unsupervised Machine Learning

Reproduce everything from `CSPC/PW4`:
`conda activate cspc && snakemake --cores 1`

## Session A — Concrete Compressive Strength (UCI ID 165, Yeh 1998)
- **Variables & units:** `cement` (kg/m^3), `slag` (kg/m^3), `ash` (kg/m^3), `water` (kg/m^3), `superplastic` (kg/m^3), `coarse_agg` (kg/m^3), `fine_agg` (kg/m^3), `age` (day), `strength` (MPa).
- **Cleaning & leakage:** 1030 -> 1005 rows (25 duplicates removed, 0 missing). Duplicate rows across train/test cause data leakage and inflate test scores. Largest scales: `coarse_agg`, `fine_agg`.
- **Linear regression:** `strength = -23.3893 + 0.1167*cement + 0.0981*slag + 0.0846*ash - 0.1314*water + 0.3315*superplastic + 0.0155*coarse_agg + 0.0206*fine_agg + 0.1106*age` (MPa). Train RMSE 10.002, Test RMSE 11.191, Test MAE 8.895, Train R2 0.6099, Adj R2 0.6059, Test R2 0.5802. Residuals vs log(age) show non-linearity.
- **Polynomial table:** d=1 (p=8, tr_rmse=10.002, te_rmse=11.191, tr_r2=0.6099, adj_r2=0.6059, te_r2=0.5802), d=2 (p=44, te_r2=0.7686), d=3 (p=164, te_rmse=5.952, te_r2=0.8813), d=4 (p=494, te_rmse=39.410, te_r2=-4.2061, adj_r2=0.9448). Chosen: d=3; d=4 overfits as p approaches n_train (804). Adjusted R2 alone does not prevent overfitting.
- **K & depth sweeps:** KNN K in {1,3,5,7,15,25,51,101} -> K=7 chosen (scaled 0.8358 vs raw 0.8209, F1 0.7660; 5-split `random_state` 0..4: [0.801, 0.8507, 0.8209, 0.8358, 0.806], spread 0.0497). Tree depth in {1,2,3,4,5,6,8,None} -> depth=5 chosen (26 leaves, acc 0.8458, F1 0.7891, root `age <= 42.00`).
- **Metrics & thresholds:** KNN_scaled (TP=54, FP=15, FN=18, TN=114, acc=0.8358, P=0.7826, R=0.7500, F1=0.7660), DecisionTree (TP=58, FP=17, FN=14, TN=112, acc=0.8458, P=0.7733, R=0.8056, F1=0.7891). Thresholds (tree): 0.3 (FP=28, FN=9, P=0.692, R=0.875), 0.5 (FP=17, FN=14, P=0.773, R=0.806), 0.7 (FP=11, FN=25, P=0.810, R=0.653), 0.9 (FP=4, FN=41, P=0.886, R=0.431). FP (accepting weak concrete) is most dangerous on site; higher thresholds cut FP at the cost of higher FN.
- **Importance & Bonus A:** Top inputs are `cement`, `age`, `superplastic` (perm: +0.1698, +0.1648, +0.1881). Importance is not causation (PW3). Bonus A linear test R2: `log(age)` = 0.8037, `log(age) + w/b` = 0.8064 (8 features vs d=3 0.8813 with 164 features).

## Session B — Wine Chemistry (UCI Wine, Forina et al.) & Snakemake (B7)
- **Raw vs Scaled PCA:** Raw PC1 = 99.81% variance (`proline` scale artifact). Scaled PCA: 8 PCs for 90% variance, PC1+PC2 = 55.41%. Figures: `results/B3_scree.png`, `results/B3_pca_raw_scatter.png`, `results/B5_pca_clusters.png`.
- **K-Means (k=3, sizes 65/51/62):** `n_init=1` inertia varies across seeds; elbow at k=3 (1277.93); minimizing inertia alone picks k=N. Clusters reflect differences in proline, color_intensity, malic_acid, and flavanoids.
- **Agreement & Bonus B:** `scaled_all` = 0.9663, `scaled_PC1_PC2` = 0.9663, `raw_unscaled` = 0.7022 (`results/B_agreement.csv`). Bonus KNN(5) test accuracy = 0.9333 (not directly fair vs full-sample clustering agreement due to train/test split and label supervision).
- **Snakemake B7:** (1) `snakemake -n` dry-run plan; (2) deleting `data/` and `results/` rebuilds all targets via `snakemake --cores 1`; (3) re-running reports nothing to be done (outputs exist and are up to date); (4) changing/forcing `session_a` reruns `session_a` and `all`, skipping `fetch` (input already present) and `session_b`.
