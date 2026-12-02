#!/bin/bash
#OAR -l {host='big19'}/core=1,walltime=48:00:00
#OAR --notify mail:lou.moulin-roussel@lip6.fr
#OAR -O logs/elicitation_%jobid%.out
#OAR -E logs/elicitation_%jobid%.err

# =====================================================================
# elicitation.py : élicitation incrémentale (CSS, regret minimax) sur les solutions
# candidates de Min-Lorenz v1 ou v2. Un job = une valeur de n et une méthode, les
# NB_INSTANCES instances traitées l'une après l'autre (un seul cœur suffit).
# Si le job est tué (walltime), relancer la même ligne : elicitation.py reprend
# là où il s'est arrêté (instances déjà dans le fichier Parquet sautées).
# =====================================================================
#
# Paramètres : n x_method [options supplémentaires de elicitation.py]
#   x_method  v2 (seuils max(c - t, 0), arrêt anticipé) | v1 (seuils max(c, t))
#   options   transmises telles quelles, par exemple :
#             --gen-inst norta --rho 0.6 --rho-col 0.6 --norta-alpha 1
#             --threshold 0.01
#
# Le dossier logs/ doit exister AVANT la soumission : mkdir -p logs
#
# 1. Mode direct (test local) :
#    ./submit_elicitation_oar_big19.sh 10 v2
#
# 2. Mode OAR, un seul job :
#    oarsub -S "./submit_elicitation_oar_big19.sh 20 v2"
#
# 3. Mode OAR array (une ligne "n x_method [options]" par job) :
#    oarsub -S ./submit_elicitation_oar_big19.sh --array-param-file params_elicitation_v2_uniform.txt
#
# =====================================================================

# En mode array, OAR peut transmettre toute la ligne en UN seul argument : on redécoupe
set -- $*
N=$1
X_METHOD=${2:-v2}
if [ $# -ge 2 ]; then shift 2; else shift $#; fi
EXTRA=("$@")          # options supplémentaires (famille de coûts, seuil...)

W_TYPE="linear_weights"
NB_INSTANCES=30
THRESHOLD=0           # seuil de regret minimax (0 = jusqu'à l'optimum dans X)

case "$N" in ''|*[!0-9]*) echo "Usage : $0 n x_method [options]  (n entier, reçu : '$N')" >&2; exit 1 ;; esac
case "$X_METHOD" in v1|v2) ;; *) echo "x_method doit être v1 ou v2 (reçu : '$X_METHOD')" >&2; exit 1 ;; esac

PROJECT_DIR=$HOME/projet_owa_min_sum
SCRIPT_DIR=$PROJECT_DIR/approx_owa_min_sum       # elicitation.py, tools.py, instance_generator.py...
EXACT_DIR=$PROJECT_DIR/results/assignment        # résultats exacts (exact_n*.csv, exact_warm_start_n*.csv)

echo "[elicitation] n=${N} x_method=${X_METHOD} w_type=${W_TYPE} threshold=${THRESHOLD} ${EXTRA[*]} (job ${OAR_JOB_ID:-local})"

# =====================================================================
# Environnement (Gurobi : calcul des regrets par programme linéaire)
# =====================================================================

source ~/venvs/gurobi-135/bin/activate

export GUROBI_HOME=$HOME/gurobi/gurobi1300/linux64
export PATH=$GUROBI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$GUROBI_HOME/lib:$LD_LIBRARY_PATH
export GRB_LICENSE_FILE=$HOME/gurobi_licenses/big19.lic

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# =====================================================================
# Appel au script Python
# =====================================================================

cd "$SCRIPT_DIR" || { echo "Dossier introuvable : $SCRIPT_DIR" >&2; exit 1; }
for f in elicitation.py tools.py instance_generator.py export_results.py instance_store.py; do
    [ -f "$f" ] || { echo "Fichier manquant dans $SCRIPT_DIR : $f" >&2; exit 1; }
done

python3 -u elicitation.py \
    --n-values "$N" \
    --x-method "$X_METHOD" \
    --w-type "$W_TYPE" \
    --nb-instances "$NB_INSTANCES" \
    --threshold "$THRESHOLD" \
    --exact-dir "$EXACT_DIR" \
    "${EXTRA[@]}"
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo "✅ Job terminé : élicitation n=${N} x_method=${X_METHOD} ${EXTRA[*]}"
else
    echo "❌ Échec du script Python (code $STATUS)" >&2
fi
exit $STATUS
