# Commandes rapides (copier-coller)

## Workflow complet (fusion + tableaux)

```bash
# Étape 1 : Fusionner tous les parquets bruts
python merge_results_elicitation.py '../../results/elicitation/raw/elicitation_*.parquet' --output ../../results/elicitation/elicitation_merged.parquet

# Étape 2 :  Intégrer l'exact et calculer les ratios
python exact_results_tools.py merge --new-glob ../../results/elicitation/elicitation_merged.parquet --exact-dir ../../results/elicitation/exact_results/

# Étape 2 : Générer les tableaux LaTeX
python make_comparison_tables.py ../../results/elicitation/elicitation_merged.parquet --output ../../results/elicitation/tables_elicitation.tex --nb-instances 30

# Étape 3 : Exporter en Excel (optionnel)
python make_readable_elicitation.py ../../results/elicitation/elicitation_merged.parquet --xlsx-agg ../../results/elicitation/elicitation_agrege.xlsx --xlsx-raw ../../results/elicitation/elicitation_brut.xlsx
```

---

## Workflows alternatifs

### Option A : Sauter la fusion (direct depuis les fichiers bruts)

```bash
# Générer les tableaux LaTeX directement
python make_comparison_tables.py --raw-dir ../../results/elicitation/raw/ \
    --output tables_elicitation.tex \
    --nb-instances 30
```

**Avantage** : Plus rapide si c'est une première exécution
**Inconvénient** : À chaque fois, recharge tous les fichiers bruts

### Option B : Seulement les tableaux LaTeX

```bash
python make_comparison_tables.py elicitation_merged.parquet \
    --output tables_elicitation.tex
```

### Option C : Seulement l'export Excel

```bash
python make_readable_elicitation.py elicitation_merged.parquet \
    --xlsx-agg elicitation_agrege.xlsx \
    --xlsx-raw elicitation_brut.xlsx
```

---

## Commandes de diagnostic

### Vérifier les colonnes du parquet fusionné

```bash
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('../../results/elicitation/elicitation_merged.parquet')
print("Colonnes:", df.columns.tolist())
print("Shape:", df.shape)
print("w_types:", sorted(df['w_type'].unique()))
print("n values:", sorted(df['n'].unique()))
EOF
```

### Compter les instances par (n, w_type)

```bash
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('../../results/elicitation/elicitation_merged.parquet')
print(df.groupby(['n', 'w_type']).size())
EOF
```

### Vérifier pas de doublons

```bash
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('../../results/elicitation/elicitation_merged.parquet')
key_cols = ['w_type', 'n', 'seed', 'instance']
n_rows = len(df)
n_unique = len(df.drop_duplicates(subset=key_cols))
print(f"Lignes totales: {n_rows}")
print(f"Lignes uniques: {n_unique}")
print(f"Doublons: {n_rows - n_unique}")
assert n_rows == n_unique, "Des doublons détectés !"
EOF
```

### Vérifier les colonnes des 3 variantes existent

```bash
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('../../results/elicitation/elicitation_merged.parquet')
variants = ['no_filter', 'k_sum_no_del', 'k_sum_del']
cols = ['time', 'nb_q', 'value', 'ratio', 'nb_sols_final']
for v in variants:
    for col in cols:
        col_name = f'min_sum_{v}_{col}'
        exists = col_name in df.columns
        print(f"  {col_name}: {'✓' if exists else '✗'}")
EOF
```

### Voir les moyennes par n et w_type

```bash
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('../../results/elicitation/elicitation_merged.parquet')
for w_type in sorted(df['w_type'].unique()):
    print(f"\n{w_type}:")
    sub = df[df['w_type'] == w_type]
    for n in sorted(sub['n'].unique()):
        count = len(sub[sub['n'] == n])
        t_exact = sub[sub['n'] == n]['exact_time'].mean()
        t_no_filter = sub[sub['n'] == n]['min_sum_no_filter_time'].mean()
        print(f"  n={n}: {count} instances, t_exact={t_exact:.3f}s, t_no_filter={t_no_filter:.3f}s")
EOF
```

---

## Nettoyage

### Supprimer les fichiers d'intermédiaire après fusion

```bash
rm ../../results/elicitation/raw/elicitation_*.parquet
# Garder elicitation_merged.parquet pour la suite
```

### Régénérer tous les tableaux

```bash
rm ../../results/elicitation/tables_elicitation.tex
python make_comparison_tables.py ../../results/elicitation/elicitation_merged.parquet \
    --output ../../results/elicitation/tables_elicitation.tex
```

---

## Compilation LaTeX

### Générer un PDF à partir des tableaux

```bash
# Simple : juste les tableaux
cat > tables_simple.tex << 'EOF'
\documentclass{article}
\usepackage{booktabs}
\usepackage{array}
\begin{document}
\section*{Résultats d'élicitation}
EOF

cat ../../results/elicitation/tables_elicitation.tex >> tables_simple.tex

cat >> tables_simple.tex << 'EOF'
\end{document}
EOF

pdflatex tables_simple.tex
```

### Générer un PDF avec mise en forme plus sophistiquée

```bash
# Voir le fichier tables_elicitation.tex généré et intégrez-le dans votre document principal
# Puis compilez normalement avec pdflatex
```

---

## Exemples de structure des données

### Une ligne du parquet fusionné

```
{
  'w_type': 's_gini_1.5_weights',
  'n': 20,
  'seed': 0,
  'instance': 5,
  'threshold': 0.0,
  'nb_sols_raw': 156,
  'ksum_reduction_time': 0.0185,
  
  'exact_time': 34.567,
  'exact_value': 1234.5,
  'exact_sol': array([...]),
  
  'min_sum_no_filter_time': 0.234,
  'min_sum_no_filter_nb_q': 7.0,
  'min_sum_no_filter_value': 1245.3,
  'min_sum_no_filter_ratio': 1.0088,
  'min_sum_no_filter_sol': array([...]),
  'min_sum_no_filter_nb_sols_final': 156,
  
  'min_sum_k_sum_no_del_time': 0.198,
  'min_sum_k_sum_no_del_nb_q': 6.0,
  'min_sum_k_sum_no_del_value': 1246.1,
  'min_sum_k_sum_no_del_ratio': 1.0094,
  'min_sum_k_sum_no_del_sol': array([...]),
  'min_sum_k_sum_no_del_nb_sols_final': 18,
  
  'min_sum_k_sum_del_time': 0.215,
  'min_sum_k_sum_del_nb_q': 5.0,
  'min_sum_k_sum_del_value': 1247.8,
  'min_sum_k_sum_del_ratio': 1.0108,
  'min_sum_k_sum_del_sol': array([...]),
  'min_sum_k_sum_del_nb_sols_final': 16,
}
```

---

## Aide-mémoire : colonnes essentielles

### Colonnes CLÉS (pour la déduplication)
```
w_type, n, seed, instance
```

### Colonnes TEMPS
```
exact_time
ksum_reduction_time
min_sum_no_filter_time
min_sum_k_sum_no_del_time
min_sum_k_sum_del_time
```

### Colonnes QUALITÉ
```
exact_value
min_sum_no_filter_value
min_sum_k_sum_no_del_value
min_sum_k_sum_del_value
min_sum_no_filter_ratio
min_sum_k_sum_no_del_ratio
min_sum_k_sum_del_ratio
```

### Colonnes QUESTIONS
```
min_sum_no_filter_nb_q
min_sum_k_sum_no_del_nb_q
min_sum_k_sum_del_nb_q
```

### Colonnes SOLUTIONS
```
nb_sols_raw
min_sum_no_filter_nb_sols_final
min_sum_k_sum_no_del_nb_sols_final
min_sum_k_sum_del_nb_sols_final
```

---

## Checklists d'exécution

### ✅ Avant de lancer la fusion

- [ ] Tous les fichiers `.parquet` bruts existent
- [ ] Pas de fichiers vides (`wc -c elicitation_*.parquet`)
- [ ] Au moins 30 fichiers (1 par (n, w_type) si n=3, w_type=10)

### ✅ Après la fusion

- [ ] `elicitation_merged.parquet` existe
- [ ] Taille raisonnable (> 10 MB si beaucoup d'instances)
- [ ] `pd.read_parquet()` fonctionne sans erreur

### ✅ Avant de générer les tableaux

- [ ] `elicitation_merged.parquet` exists
- [ ] Colonnes attendues présentes (voir aide-mémoire)
- [ ] Pas de NaN massifs dans les colonnes clés

### ✅ Après la génération des tableaux

- [ ] `tables_elicitation.tex` existe
- [ ] `grep -c "\\\\begin{tabular}"` retourne 4 × nombre_w_types
- [ ] Pas d'erreur LaTeX évidente (fichier non vide)

---

## Paramètres utiles

```bash
# --nb-instances : nombre minimum d'instances pour inclure une ligne dans le tableau ratio
# Default: 30
python make_comparison_tables.py ... --nb-instances 30

# --output : chemin du fichier de sortie
# Default: tables_elicitation.tex, elicitation_merged.parquet, etc.
python make_comparison_tables.py ... --output mon_fichier.tex

# --raw-dir : répertoire des fichiers bruts (alternative à un input fusionné)
python make_comparison_tables.py --raw-dir mon/repertoire/ --output output.tex

# --xlsx-agg / --xlsx-raw : chemins des fichiers Excel
python make_readable_elicitation.py ... --xlsx-agg agg.xlsx --xlsx-raw raw.xlsx
```

---

## Scripts bash pratiques

### Lancer tout le pipeline en une ligne

```bash
#!/bin/bash
set -e

echo "1. Fusion..."
python merge_results_elicitation.py '../../results/elicitation/raw/elicitation_*.parquet' \
    --output elicitation_merged.parquet

echo "2. Tableaux LaTeX..."
python make_comparison_tables.py elicitation_merged.parquet \
    --output tables_elicitation.tex

echo "3. Excel..."
python make_readable_elicitation.py elicitation_merged.parquet \
    --xlsx-agg elicitation_agrege.xlsx \
    --xlsx-raw elicitation_brut.xlsx

echo "✓ Done!"
```

### Vérifier et lister les fichiers générés

```bash
#!/bin/bash

echo "=== Fichiers générés ==="
ls -lh elicitation_merged.parquet tables_elicitation.tex elicitation_*.xlsx 2>/dev/null || echo "Certains fichiers manquent"

echo ""
echo "=== Contenu du parquet ==="
python3 << 'EOF'
import pandas as pd
df = pd.read_parquet('elicitation_merged.parquet')
print(f"Lignes: {len(df)}")
print(f"Colonnes: {len(df.columns)}")
print(f"w_types: {len(df['w_type'].unique())}")
print(f"Taille: {df.memory_usage(deep=True).sum() / 1e6:.1f} MB")
EOF
```
