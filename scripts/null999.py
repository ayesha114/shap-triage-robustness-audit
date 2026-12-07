"""Composition-aware null models with many replicates and empirical p-values (offline, from saved SHAP group shares)."""
import sys, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
R = pd.read_csv(sys.argv[1], index_col=0).drop(columns=["cluster"], errors="ignore")
REPS4, REPS_OTHER = int(sys.argv[2]), int(sys.argv[3])
def sil(Z, k, seed=42): return silhouette_score(Z, KMeans(k, n_init=10, random_state=seed).fit_predict(Z))
EPS = 1e-3                                    # pseudo-count (percentage points) added to every share before closure, so log-ratios exist
P = (R.values + EPS) / (R.values + EPS).sum(1, keepdims=True)
def clr(Q): L = np.log(Q); return L - L.mean(1, keepdims=True)
Zs, Zc = StandardScaler().fit_transform(R), StandardScaler().fit_transform(clr(P))
m, v = P.mean(0), P.var(0); a0 = np.median(m * (1 - m) / v - 1); alpha = m * a0      # Dirichlet by method of moments
mu, C = clr(P).mean(0), np.cov(clr(P).T)                                             # Gaussian in CLR space
rng = np.random.default_rng(2026); rows = []
print("zero shares in data:", int((R.values == 0).sum()), "of", R.size, "| alpha0 =", round(a0, 2), flush=True)
for k in range(2, 9):
    reps = REPS4 if k == 4 else REPS_OTHER; d, g = [], []
    for _ in range(reps):
        D = rng.dirichlet(alpha, size=len(P)); d.append(sil(StandardScaler().fit_transform(D), k))
        G = rng.multivariate_normal(mu, C, size=len(P)); g.append(sil(StandardScaler().fit_transform(G), k))
    d, g = np.array(d), np.array(g); os_, oc = sil(Zs, k), sil(Zc, k)
    rows.append(dict(K=k, replicates=reps, sil_shares=os_, dirichlet_mean=d.mean(), dirichlet_sd=d.std(ddof=1),
                     p_dirichlet=(1 + (d >= os_).sum()) / (1 + reps), sil_clr=oc, gauss_clr_mean=g.mean(), gauss_clr_sd=g.std(ddof=1),
                     p_gauss_clr=(1 + (g >= oc).sum()) / (1 + reps), gauss_q95=np.quantile(g, 0.95)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).round(4).to_csv("table_compositional_null_999.csv", index=False)
print("done")
