# AIE 501 – SEERA üzerinde RCA (Ishikawa + 5 Neden) analizi

Veri: SEERA (Mustafa & Osman, PROMISE'20) – `data/SEERA_cost_estimation_dataset.xlsx`.

## Çalıştırma (Python 3.9+)

    pip install -r requirements.txt
    python run_all.py          # tüm hat: analiz + şekiller (yaklaşık 1-3 dk)

Betikler hangi klasörden çalıştırılırsa çalıştırılsın doğru dizine geçer.
Ekrana tablo ve özet yazdırılır; şekiller pencere açmaz, dosyaya kaydedilir:

- `results/*.csv, summary.json` – sayısal çıktılar
- `figures/*.png` – şekiller (histogram, dal grafiği, balık kılçığı, etkileşim)

Tek tek: `python rca_analysis.py`, `python make_fishbone.py`, `python make_interaction.py`.
Sabit tohum 42. LaTeX: `cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main`
(şekiller `../figures/` altından alınır).
