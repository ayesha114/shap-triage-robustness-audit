"""Offline analyses from saved outputs: composition-aware nulls, Holm correction, retrieval CIs, judge agreement."""
import numpy as np, pandas as pd, json, sys
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, cohen_kappa_score
from scipy import stats
R = pd.read_csv("high_risk_group_shap_shares.csv", index_col=0).drop(columns=["cluster"], errors="ignore")
out = {}
def sil(Z, k, seed=42): return silhouette_score(Z, KMeans(k, n_init=10, random_state=seed).fit_predict(Z))
Zs = StandardScaler().fit_transform(R)
out["check_sil_k4_standardized"] = round(sil(Zs, 4), 4)
# composition-aware representation: centred log-ratio (shares + small pseudo-count)
P = (R.values + 1e-3) / (R.values + 1e-3).sum(1, keepdims=True)
L = np.log(P); CLR = L - L.mean(1, keepdims=True)
Zc = StandardScaler().fit_transform(CLR)
rng = np.random.default_rng(0); REPS = 20
# null 1: Dirichlet fitted by method of moments (preserves constant sum, means, average dispersion; no clusters)
m = P.mean(0); v = P.var(0); a0 = np.median(m * (1 - m) / v - 1); alpha = m * a0
# null 2: multivariate Gaussian in CLR space with the observed covariance (unimodal, preserves correlations)
mu, C = CLR.mean(0), np.cov(CLR.T)
rows = []
for k in range(2, 9):
    d_null, g_null, d_null_clr = [], [], []
    for _ in range(REPS):
        D = rng.dirichlet(alpha, size=len(P)) * 100
        d_null.append(sil(StandardScaler().fit_transform(D), k))
        Dl = np.log(D / 100 + 1e-12); Dc = Dl - Dl.mean(1, keepdims=True); d_null_clr.append(sil(StandardScaler().fit_transform(Dc), k))
        G = rng.multivariate_normal(mu, C, size=len(P)); g_null.append(sil(StandardScaler().fit_transform(G), k))
    rows.append(dict(K=k, sil_shares=sil(Zs, k), dirichlet_null=np.mean(d_null), dirichlet_null_sd=np.std(d_null),
                     sil_clr=sil(Zc, k), clr_gauss_null=np.mean(g_null), clr_gauss_null_sd=np.std(g_null),
                     dirichlet_null_clr=np.mean(d_null_clr)))
comp = pd.DataFrame(rows).round(4); comp.to_csv("table_compositional_null.csv", index=False); print(comp.to_string())
# Holm correction for the model-comparison tests
sig = pd.read_csv("table_significance.csv")
def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for r, i in enumerate(o): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj
sig["p_holm"] = holm(sig.p_value).round(4); sig.to_csv("table_significance_holm.csv", index=False); print(sig.to_string())
# Retrieval relevance: per-provider nDCG, paired differences with bootstrap CIs and Wilcoxon + Holm
import os
_find = lambda name: name if os.path.exists(name) else os.path.join("..", "annotations", name)   # results/ or ../annotations/
f = pd.read_csv(sys.argv[1]); key = pd.read_csv(_find("annotation_key_DO_NOT_SHARE.csv")); llm = pd.read_csv(_find("annotation_llm_judge.csv"))
f["ref"] = f[["relevance_A", "relevance_B"]].mean(axis=1); f = f.merge(llm[["item_id", "relevance_LLM"]], on="item_id")
def ndcg_table(col):
    rel = f.set_index("item_id")[col].astype(float); res = {}
    for meth in ["random", "pure", "mmr", "hybrid", "rule_only"]:
        k = key[key.method == meth].copy(); k["rel"] = k.item_id.map(rel); v = {}
        for p, d in k.groupby("provider"):
            dcg = sum(r / np.log2(rk + 1) for r, rk in zip(d.rel, d["rank"]))
            ideal = sorted(rel[f.provider.values == p].values, reverse=True)[:6]
            v[p] = dcg / sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
        res[meth] = pd.Series(v)
    return pd.DataFrame(res)
def summ(col):
    rel = f.set_index("item_id")[col].astype(float); s = {}
    for meth in ["random", "pure", "mmr", "hybrid", "rule_only"]:
        k = key[key.method == meth]; r = k.item_id.map(rel); s[meth] = dict(mean=r.mean(), high=(r >= 2).mean())
    return pd.DataFrame(s).T
N_ref, N_llm = ndcg_table("ref"), ndcg_table("relevance_LLM")
def ci(x, B=5000, seed=0):
    r = np.random.default_rng(seed); x = np.asarray(x); bs = r.choice(x, (B, len(x))).mean(1); return np.percentile(bs, [2.5, 97.5])
rel_rows = []
for meth in N_ref.columns:
    lo, hi = ci(N_ref[meth]); lo2, hi2 = ci(N_llm[meth])
    rel_rows.append(dict(method=meth, ref_mean=summ("ref").loc[meth, "mean"], ref_high=summ("ref").loc[meth, "high"],
                         ref_ndcg=N_ref[meth].mean(), ref_lo=lo, ref_hi=hi, llm_ndcg=N_llm[meth].mean(), llm_lo=lo2, llm_hi=hi2))
rel = pd.DataFrame(rel_rows).round(3); rel.to_csv("table_relevance_with_ci.csv", index=False); print(rel.to_string())
pairs = [("hybrid", "pure"), ("hybrid", "mmr"), ("rule_only", "hybrid"), ("pure", "random"), ("mmr", "pure")]
pr = []
for a, b in pairs:
    d = N_ref[a] - N_ref[b]; lo, hi = ci(d); w = stats.wilcoxon(N_ref[a], N_ref[b], zero_method="wilcox") if (d != 0).any() else None
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan
    pr.append(dict(comparison=f"{a} - {b}", mean_diff=d.mean(), ci_lo=lo, ci_hi=hi, effect_dz=dz, p_wilcoxon=w.pvalue if w else 1.0))
pr = pd.DataFrame(pr); pr["p_holm"] = holm(pr.p_wilcoxon); pr = pr.round(4); pr.to_csv("table_relevance_paired.csv", index=False); print(pr.to_string())
agree = dict(kappa_A_B=cohen_kappa_score(f.relevance_A, f.relevance_B, weights="quadratic"),
             exact_agreement_A_B=(f.relevance_A == f.relevance_B).mean(),
             kappa_A_LLM=cohen_kappa_score(f.relevance_A, f.relevance_LLM.astype(int), weights="quadratic"),
             kappa_B_LLM=cohen_kappa_score(f.relevance_B, f.relevance_LLM.astype(int), weights="quadratic"),
             spearman_ref_LLM=stats.spearmanr(f.ref, f.relevance_LLM).correlation)
agree = {k: round(float(v), 3) for k, v in agree.items()}; print(agree); json.dump(agree, open("agreement.json", "w"), indent=1)
