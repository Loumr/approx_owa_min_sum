"""
diag_warm_start.py : pourquoi les résultats exacts avec warm start n'apparaissent pas ?

Usage (dans le dossier où tu lances export_results.py) :
    python diag_warm_start.py ../results/assignment
"""
import glob
import os
import sys

import pandas as pd

results_dir = sys.argv[1] if len(sys.argv) > 1 else "../results/assignment"

# 1. Quel export_results.py est importé, et est-il à jour ?
import export_results as er
print("1. export_results importé depuis :", os.path.abspath(er.__file__))
print("   version avec warm start :", hasattr(er, "WARM_START_METHOD"))
print("   motifs lus :", er.PATTERNS)

# 2. Quels fichiers warm start existent dans le dossier ?
print("\n2. Dossier de résultats :", os.path.abspath(results_dir),
      "(existe)" if os.path.isdir(results_dir) else "(N'EXISTE PAS)")
warm_files = sorted(glob.glob(os.path.join(results_dir, "**", "*warm*"), recursive=True))
print(f"   {len(warm_files)} fichier(s) contenant 'warm' :")
for f in warm_files:
    print("    ", os.path.relpath(f, results_dir))

# 3. Ces fichiers sont-ils reconnus par les motifs ?
found = {f for p in er.PATTERNS
         for f in glob.glob(os.path.join(results_dir, "**", p), recursive=True)}
print("\n3. Reconnus par les motifs :")
for f in warm_files:
    print("    ", "oui" if f in found else "NON", "-", os.path.basename(f))

# 4. Contenu de chaque fichier warm start
print("\n4. Contenu :")
for f in warm_files:
    if not f.endswith(".csv"):
        continue
    d = pd.read_csv(f)
    cols = [c for c in ("method", "warm_start", "instance_tag", "gen_inst", "status") if c in d]
    print("    ", os.path.basename(f), f"- {len(d)} ligne(s)")
    for c in cols:
        print(f"         {c}: {d[c].astype(str).value_counts().to_dict()}")

# 5. Ce que load_results en fait
print("\n5. Après load_results :")
df = er.load_results(results_dir)
exact = df[df["method"].astype(str).str.startswith("exact")]
print(exact.groupby(["method", "instance_tag", "w_type", "n"], dropna=False)
      .size().rename("nb lignes").to_string())
