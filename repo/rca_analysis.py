#!/usr/bin/env python3
"""AIE 501 - SEERA verisiyle post-mortem Kok Neden Analizi (Ishikawa + 5 Neden).
Kullanim:  python rca_analysis.py   (sabit tohum: 42)"""
import json, warnings
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # nereden calistirilirsa calistirilsin dogru dizin
os.makedirs("results", exist_ok=True); os.makedirs("figures", exist_ok=True)
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
SEED = 42; THR = 2.0           # siddetli sapma esigi: R >= 2
np.random.seed(SEED)
XL = "data/SEERA_cost_estimation_dataset.xlsx"
print("[1/6] Veri okunuyor ...", flush=True)

# ---------- 1. Veri ----------
grp = pd.read_excel(XL, header=None, nrows=1).iloc[0].ffill()      # ust satir: kategori
df = pd.read_excel(XL, header=1, na_values=["?", "N/A"])
df.columns = [str(c).strip() for c in df.columns]
cat = {c: g for c, g in zip(df.columns, grp.values)}
for c in df.columns:
    if df[c].dtype == object:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace("%", "").str.replace("\\", ""), errors="coerce")
df["R"] = df["Actual duration"] / df["Estimated  duration"]          # sapma orani
assert np.allclose(df["R"], df["Actual effort"] / df["Estimated effort"])  # efor sapmasi = takvim sapmasi
df["severe"] = (df["R"] >= THR).astype(int)
gain = df["% project gain (loss)"]
out = {"n": len(df), "n_severe": int(df.severe.sum()), "median_R": float(df.R.median()),
       "mean_R": float(df.R.mean()), "n_R_gt1": int((df.R > 1).sum()),
       "n_gain_known": int(gain.notna().sum()), "n_loss": int((gain < 0).sum()),
       "loss_given_severe": int(((gain < 0) & (df.severe == 1)).sum()),
       "known_given_severe": int((gain.notna() & (df.severe == 1)).sum()),
       "loss_given_nonsevere": int(((gain < 0) & (df.severe == 0)).sum()),
       "known_given_nonsevere": int((gain.notna() & (df.severe == 0)).sum())}
tab = pd.crosstab(df.severe[gain.notna()], (gain[gain.notna()] < 0).astype(int))
out["fisher_loss_p"] = float(stats.fisher_exact(tab.values)[1])
out["fisher_loss_or"] = float(stats.fisher_exact(tab.values)[0])

# ---------- 2. Ozellik kumesi (sizinti yok) ----------
leak = ["ProjID", "Actual duration", "Actual effort", "Estimated effort", "% project gain (loss)",
        "R", "severe", "Estimated size", "Outsourcing impact", "Degree of standards usage",
        "Organization id", "Year of project"]
feats = [c for c in df.columns if c not in leak and pd.api.types.is_numeric_dtype(df[c])
         and df[c].isna().mean() <= 0.30 and df[c].nunique() > 1]
branch_map = {"General Information": "Planlama/Bağlam", "Size": "Planlama/Bağlam", "Effort": "Planlama/Bağlam",
              "Environment": "Kurum/Ortam", "Users": "Kullanıcı/Müşteri", "Developers": "Ekip/İnsan",
              "Project": "Süreç/Yönetim", "Product": "Ürün"}
branch = {c: branch_map[cat[c]] for c in feats}
out["n_features"] = len(feats)

# ---------- 3. Tek degiskenli testler ----------
def cliff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (np.sum(a[:, None] > b[None, :]) - np.sum(a[:, None] < b[None, :])) / (len(a) * len(b))
rows = []
y = df.severe.values
for c in feats:
    x = df[c]; m = x.notna()
    a, b = x[m & (y == 1)], x[m & (y == 0)]
    if len(a) < 5 or len(b) < 5: continue
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rho, prho = stats.spearmanr(x[m], np.log(df.R[m]))
    rows.append((c, branch[c], len(a) + len(b), cliff(a, b), p, rho, prho))
uni = pd.DataFrame(rows, columns=["ozellik", "dal", "n", "cliff_delta", "p", "spearman_logR", "p_rho"])
# Benjamini-Hochberg
o = uni.p.rank(method="first").astype(int); mm = len(uni)
q = (uni.p * mm / o).values
order = np.argsort(-o.values); qs = np.minimum.accumulate(q[order]); qf = np.empty(mm); qf[order] = np.minimum(qs, 1)
uni["q_bh"] = qf
uni["abs_delta"] = uni.cliff_delta.abs()
uni = uni.sort_values("p").reset_index(drop=True)
uni.to_csv("results/univariate_tests.csv", index=False)
out["n_tests"] = int(mm); out["n_sig_p05"] = int((uni.p < .05).sum()); out["n_sig_q10"] = int((uni.q_bh < .10).sum())

# bootstrap GA (Cliff delta) ilk 8 ozellik
rng = np.random.default_rng(SEED); ci = []
for c in uni.ozellik[:8]:
    x = df[c]; m = x.notna(); d = pd.DataFrame({"x": x[m], "y": y[m]}); bs = []
    for _ in range(2000):
        s = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
        if s.y.nunique() < 2: continue
        bs.append(cliff(s.x[s.y == 1], s.x[s.y == 0]))
    ci.append((c, *np.percentile(bs, [2.5, 97.5])))
pd.DataFrame(ci, columns=["ozellik", "ci_lo", "ci_hi"]).to_csv("results/bootstrap_ci_top8.csv", index=False)

# ---------- 4. Dal agirliklari (Ishikawa) ----------
def sig_tbl(thr):
    s = uni[uni.p < thr]
    return s.groupby("dal").size()
bt = uni.groupby("dal").agg(ozellik_sayisi=("ozellik", "size"), medyan_abs_delta=("abs_delta", "median"),
                            p05=("p", lambda s: int((s < .05).sum())), q10=("q_bh", lambda s: int((s < .10).sum())))
bt["p05_orani"] = bt.p05 / bt.ozellik_sayisi
# Permutasyon testi: dal basina p<.05 sayisi rastgele etiketle beklenenden fazla mi?
perm = {k: [] for k in bt.index}
Xn = df[uni.ozellik]
for _ in range(500):
    yp = rng.permutation(y); cnt = {k: 0 for k in bt.index}
    for c, br in zip(uni.ozellik, uni.dal):
        x = Xn[c]; m = x.notna()
        a, b = x[m & (yp == 1)], x[m & (yp == 0)]
        if stats.mannwhitneyu(a, b).pvalue < .05: cnt[br] += 1
    for k in cnt: perm[k].append(cnt[k])
bt["beklenen_rastgele"] = [np.mean(perm[k]) for k in bt.index]
bt["perm_p"] = [(np.sum(np.array(perm[k]) >= bt.p05[k]) + 1) / 501 for k in bt.index]

# ---------- 5. Cok degiskenli dogrulama ----------
X = df[feats]; cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(500, min_samples_leaf=3, random_state=SEED))
auc_rf = cross_val_score(rf, X, y, cv=cv, scoring="roc_auc")
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
auc_lr = cross_val_score(lr, X, y, cv=cv, scoring="roc_auc")
# kalibrasyon: etiket permutasyonu ile AUC
auc_perm = np.mean([cross_val_score(lr, X, rng.permutation(y), cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=i), scoring="roc_auc").mean() for i in range(20)])
out.update(auc_rf=float(auc_rf.mean()), auc_rf_sd=float(auc_rf.std()), auc_lr=float(auc_lr.mean()),
           auc_lr_sd=float(auc_lr.std()), auc_perm=float(auc_perm))
bt.sort_values("p05_orani", ascending=False).to_csv("results/branch_weights.csv")

# ---------- 6. Erken uyari skoru (sade) ----------
top = [c for c in uni.ozellik[:6]]
sc = df[top].copy()
for c in top:                                    # yonu sapma ile pozitif iliskili olacak sekilde isaretle
    d = uni.set_index("ozellik").loc[c, "cliff_delta"]
    z = (sc[c] - sc[c].median()) / (sc[c].std() or 1); sc[c] = z * np.sign(d)
score = sc.mean(axis=1).fillna(0); df["score"] = score
auc_score = float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score(y, score))
out["early_warning_features"] = top; out["early_warning_auc_insample"] = auc_score
Xs = df[top]
auc_top = cross_val_score(make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000)), Xs, y, cv=cv, scoring="roc_auc")
out["auc_top6_lr_cv"] = float(auc_top.mean())

# ---------- 6b. 5 Neden zinciri icin dogrulama ----------
E = "Economic instability impact"; SQ = "Schedule quality"
exp = (df[E] >= 3)                                   # kesifsel esik (post hoc): >=3 etki bayragi
ct = pd.crosstab(exp, df.severe).values              # [[nonexp_nonsev, nonexp_sev],[exp_nonsev, exp_sev]]
orr = (ct[1, 1] * ct[0, 0]) / (ct[1, 0] * ct[0, 1]); se = np.sqrt((1 / ct).sum())
out["exposed_n"] = int(exp.sum()); out["exposed_sev_rate"] = float(df.severe[exp].mean())
out["nonexposed_sev_rate"] = float(df.severe[~exp].mean())
out["exposure_or"] = float(orr); out["exposure_or_ci"] = [float(np.exp(np.log(orr) - 1.96 * se)), float(np.exp(np.log(orr) + 1.96 * se))]
out["exposure_fisher_p"] = float(stats.fisher_exact(ct)[1])
out["R_quantiles_exposed"] = {str(q): float(df.R[exp].quantile(q)) for q in (.5, .8, .9)}
out["R_quantiles_nonexposed"] = {str(q): float(df.R[~exp].quantile(q)) for q in (.5, .8, .9)}
for lab, m in (("exposed", exp), ("nonexposed", ~exp)):
    d = df[m]; poor = d[SQ] >= 3; good = d[SQ] <= 2
    out[f"sched_mod_{lab}"] = {"n_poor": int(poor.sum()), "sev_poor": float(d.severe[poor].mean()),
        "n_good": int(good.sum()), "sev_good": float(d.severe[good].mean()),
        "mwu_p": float(stats.mannwhitneyu(d.R[poor], d.R[good]).pvalue)}
chain = [("Team continuity", "R"), ("Users stability", "R"), (E, "Team continuity"), (E, "Users stability"),
         ("Government policy impact", E), ("Income satisfaction", E)]
out["chain_rho"] = {f"{a}|{b}": [float(stats.spearmanr(df[a], df[b], nan_policy='omit')[0]),
                                 float(stats.spearmanr(df[a], df[b], nan_policy='omit')[1])] for a, b in chain}
cols = ["ProjID", "R", E, "Government policy impact", "Income satisfaction", "Team continuity",
        "User resistance", "Dedicated team members", SQ, "Team size"]
case = df.assign(gain=gain)[(gain < 0) & (df.severe == 1)][cols + ["gain", "score"]]
case.to_csv("results/case_loss_and_severe.csv", index=False)
out["case_ids"] = case.ProjID.tolist()
out["n_case_exposed"] = int((case[E] >= 3).sum())
# erken uyari skoru yuksek ceyreklik
q4 = df.score >= df.score.quantile(.75)
out["score_top_quartile_sev_rate"] = float(df.severe[q4].mean()); out["score_rest_sev_rate"] = float(df.severe[~q4].mean())
out["score_top_quartile_n"] = int(q4.sum())


# ---------- 6c. Duyarlilik analizi ve kuruluş-gruplu CV ----------
from sklearn.model_selection import GroupKFold
sens = []
for thr in (1.5, 2.0, 3.0):
    yt = (df.R >= thr).astype(int).values; ps = []
    for c in feats:
        x = df[c]; m = x.notna(); a, b = x[m & (yt == 1)], x[m & (yt == 0)]
        if len(a) >= 5 and len(b) >= 5: ps.append((c, stats.mannwhitneyu(a, b).pvalue))
    ps = sorted(ps, key=lambda t: t[1])
    ctt = pd.crosstab(exp, yt).values; orr_t = (ctt[1, 1] * ctt[0, 0]) / (ctt[1, 0] * ctt[0, 1])
    sens.append({"thr": thr, "n_severe": int(yt.sum()), "n_p05": int(sum(p < .05 for _, p in ps)),
                 "top": ps[0][0], "top_p": float(ps[0][1]), "exposure_or": float(orr_t),
                 "exposure_p": float(stats.fisher_exact(ctt)[1]), "rf_auc": float(cross_val_score(rf, X, yt, cv=cv, scoring="roc_auc").mean())})
out["sensitivity"] = sens; pd.DataFrame(sens).to_csv("results/sensitivity.csv", index=False)
groups = df["Organization id"].values; gaucs = {"rf": [], "lr": []}
for rep in range(5):
    perm_g = np.random.default_rng(rep).permutation(np.unique(groups)); gmap = {g: i for i, g in enumerate(perm_g)}
    gg = np.array([gmap[g] for g in groups])
    for name, mdl in (("rf", rf), ("lr", lr)):
        gaucs[name].append(cross_val_score(mdl, X, y, cv=GroupKFold(n_splits=5), groups=gg, scoring="roc_auc").mean())
out["group_cv_auc_rf"] = float(np.mean(gaucs["rf"])); out["group_cv_auc_lr"] = float(np.mean(gaucs["lr"]))
out["n_orgs"] = int(df["Organization id"].nunique())

# ---------- 7. Spearman agi (5 Neden baglari icin) ----------
cor = df[feats + ["R"]].corr(method="spearman")
cor.to_csv("results/spearman_matrix.csv")
json.dump(out, open("results/summary.json", "w"), indent=1, ensure_ascii=False)
df[["ProjID", "R", "severe", "score"] + top].to_csv("results/project_scores.csv", index=False)

# ---------- 8. Sekiller ----------
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(3.4, 2.3))
ax.hist(np.log2(df.R), bins=22, color="#4c78a8"); ax.axvline(np.log2(THR), color="#d62728", ls="--")
ax.set_xticks(np.log2([.5, 1, 2, 4, 8])); ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
ax.set_xlabel("Sapma oranı R (gerçek/tahmini, log ölçek)"); ax.set_ylabel("Proje sayısı"); fig.tight_layout()
fig.savefig("figures/fig_hist.png", dpi=300)
fig, ax = plt.subplots(figsize=(3.4, 2.5))
b = bt.sort_values("p05_orani", ascending=False)
ax.bar(range(len(b)), b.p05_orani * 100, color="#4c78a8", label="p<0.05 oranı (%)")
ax.axhline(5, color="#d62728", ls="--", lw=.8, label="Rastgele beklenti (%5)")
ax.set_xticks(range(len(b))); ax.set_xticklabels(b.index, rotation=30, ha="right"); ax.set_ylabel("Anlamlı özellik oranı (%)")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig("figures/fig_branch.png", dpi=300)
print(json.dumps(out, indent=1, ensure_ascii=False)); print(bt.round(3)); print(uni.head(20).round(4).to_string())

print("\n=== OZET ===")
print(f"Proje sayisi: {len(df)} | siddetli asim (R>=2): {int(df.severe.sum())} (%{100*df.severe.mean():.1f})")
print("RF CV AUC: %.2f | LR CV AUC: %.2f | kurulusa gore gruplu RF: %.2f" % (out.get("auc_rf", float("nan")), out.get("auc_lr", float("nan")), out.get("group_cv_auc_rf", float("nan"))))
print("Uretilen dosyalar:")
for d in ("results", "figures"):
    for f in sorted(os.listdir(d)): print("  ", d + "/" + f)
print("Sirada: python make_fishbone.py ; python make_interaction.py")
