import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('figures', exist_ok=True)
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
bw = pd.read_csv("results/branch_weights.csv").set_index("dal")
un = pd.read_csv("results/univariate_tests.csv")
tr = {"Economic instability impact": "Ekonomik istikrarsızlık", "Income satisfaction": "Gelir tatminsizliği",
      "Team continuity": "Ekip terk oranı", "Government policy impact": "Olumsuz hükûmet politikası",
      "User resistance": "Kullanıcı direnci", "Dedicated team members": "Tam adanmış üye sayısı (−)",
      "Clarity of manual system": "Manuel sistem belirsizliği", "Users stability": "Kullanıcı kararsızlığı",
      "Development team management": "Ekip yönetimi zayıflığı", "Team cohesion": "Ekip uyumsuzluğu",
      "Schedule quality": "Zaman planı kalitesi", "User manual": "Kullanıcı kılavuzu (−)",
      "Requirements flexibility": "Gereksinim esnekliği"}
fig, ax = plt.subplots(figsize=(7.1, 3.1)); ax.set_xlim(0, 100); ax.set_ylim(0, 60); ax.axis("off")
ax.annotate("", xy=(80, 30), xytext=(3, 30), arrowprops=dict(arrowstyle="-|>", lw=2, color="#333"))
ax.text(90, 30, "Şiddetli süre/efor\naşımı\n(R ≥ 2; 45/120)", ha="center", va="center", fontsize=8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.4", fc="#fde0dd", ec="#c51b8a"))
branches = [("Kurum/Ortam", 20, 1), ("Kullanıcı/Müşteri", 46, 1), ("Ekip/İnsan", 72, 1),
            ("Süreç/Yönetim", 20, -1), ("Planlama/Bağlam", 46, -1), ("Ürün", 72, -1)]
for name, x, d in branches:
    sig = bw.loc[name, "perm_p"] < .05
    col = "#08519c" if sig else "#888888"; ls = "-" if sig else "--"
    ax.plot([x - 14, x], [30 + d * 22, 30], color=col, lw=1.6, ls=ls)
    ax.text(x - 14, 30 + d * 25, f"{name}\n{int(bw.loc[name,'p05'])}/{int(bw.loc[name,'ozellik_sayisi'])} anlamlı, perm. p={bw.loc[name,'perm_p']:.3f}",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col))
    t = un[(un.dal == name) & (un.p < .05)].sort_values("p")
    for i, (_, r) in enumerate(t.head(4).iterrows()):
        yy = 30 + d * (19 - 4.2 * i) ; xx = x - 14 + (22 - 4.2 * i) * 0.62 * 0 + (x - (x - 14)) * ((yy - 30 - d * 22) / (-d * 22))
        ax.plot([xx - 3.2, xx], [yy, yy], color=col, lw=.8, ls=ls)
        ax.text(xx - 3.4, yy, tr.get(r.ozellik, r.ozellik), ha="right", va="center", fontsize=5.8, color="#222")
fig.tight_layout(); fig.savefig("figures/fig_fishbone.png", dpi=300)

print("Yazildi: figures/fig_fishbone.png")
