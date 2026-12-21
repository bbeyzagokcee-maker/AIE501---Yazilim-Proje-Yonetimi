import os; os.chdir(os.path.dirname(os.path.abspath(__file__))); os.makedirs('figures', exist_ok=True)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size":8,"font.family":"DejaVu Serif"})
g=["Maruz değil","Maruz ($E\\geq3$)"]; good=[25.7,54.5]; poor=[50.0,61.5]; n=[(70,14),(22,13)]
x=np.arange(2); w=.34
fig,ax=plt.subplots(figsize=(3.4,2.3),dpi=300)
b1=ax.bar(x-w/2,good,w,color="#4C78A8",label="İyi plan (SQ≤2)")
b2=ax.bar(x+w/2,poor,w,color="#E45756",label="Zayıf plan (SQ≥3)")
for i in range(2):
    ax.text(x[i]-w/2,good[i]+1.5,f"%{good[i]}\nn={n[i][0]}",ha="center",fontsize=6.5)
    ax.text(x[i]+w/2,poor[i]+1.5,f"%{poor[i]}\nn={n[i][1]}",ha="center",fontsize=6.5)
ax.set_xticks(x); ax.set_xticklabels(g); ax.set_ylim(0,80); ax.set_ylabel("Şiddetli aşım oranı (%)")
ax.legend(frameon=False,fontsize=6.5,loc="upper left"); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/fig_interaction.png")

print("Yazildi: figures/fig_interaction.png")
