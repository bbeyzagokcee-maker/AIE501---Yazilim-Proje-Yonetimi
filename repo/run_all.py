"""Tum hatti sirayla calistirir: python run_all.py"""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
for s in ("rca_analysis.py", "make_fishbone.py", "make_interaction.py"):
    print("\n>>>", s, flush=True)
    subprocess.run([sys.executable, os.path.join(here, s)], check=True)
print("\nBitti. Sonuclar: results/ ve figures/")
