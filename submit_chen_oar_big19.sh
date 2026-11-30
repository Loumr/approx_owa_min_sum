#!/bin/bash
#OAR -l {host='big19'}/core=4,walltime=30:00:00
#OAR --notify mail:lou.moulin-roussel@lip6.fr
#OAR -O logs/chen_%jobid%.out
#OAR -E logs/chen_%jobid%.err

# =====================================================================
# ordered_opt.py : algorithme de Chen et al. (version récursive), avec ou sans alpha
# Un job = une configuration (n, delta, eps, alpha), NB_INSTANCES instances résolues
# en parallèle sur les 4 cœurs réservés, avec un budget total de TIME_LIMIT s
# (mêmes réglages que submit_min_lorenz_oar_big19.sh, pour comparer à armes égales).
# =====================================================================
#
# Paramètres : n delta eps [alpha] [options supplémentaires de ordered_opt.py]
#   alpha   0 (défaut) = Chen et al. sans élagage
#   options transmises telles quelles, après alpha (alpha est alors obligatoire), par exemple :
#           50 0.3 0.3 0 --gen-inst norta --rho 0.6 --rho-col 0.6 --norta-alpha 1
#
# Le dossier logs/ doit exister AVANT la soumission : mkdir -p logs
#
# 1. Mode direct (test local) :
#    ./submit_chen_oar_big19.sh 10 0.3 0.3
#
# 2. Mode OAR, un seul job :
#    oarsub -S "./submit_chen_oar_big19.sh 20 0.1 0.1"
#
# 3. Mode OAR array (une ligne "n delta eps [alpha]" par job) :
#    oarsub -S ./submit_chen_oar_big19.sh --array-param-file params_chen_uniform.txt
#
# =====================================================================

# En mode array, OAR peut transmettre toute la ligne en UN seul argument : on redécoupe
set -- $*
N=$1
DELTA=$2
EPS=$3
ALPHA=${4:-0}
if [ $# -ge 4 ]; then shift 4; else shift $#; fi
EXTRA=("$@")          # options supplémentaires (famille de coûts, paramètres...)
W_TYPE="linear_weights"
GEN_INST="uniform"
NB_INSTANCES=30
TIME_LIMIT=1900          # budget total (s, temps réel) pour les NB_INSTANCES instances

case "$N" in ''|*[!0-9]*) echo "Usage : $0 n delta eps [alpha]  (n entier, reçu : '$N')" >&2; exit 1 ;; esac
if [ -z "$DELTA" ] || [ -z "$EPS" ]; then
    echo "Usage : $0 n delta eps [alpha]" >&2
    exit 1
fi

PROJECT_DIR=$HOME/projet_owa_min_sum
SCRIPT_DIR=$PROJECT_DIR/approx_owa_min_sum   # ordered_opt.py écrit dans ../results/assignment

echo "[chen] n=${N} delta=${DELTA} eps=${EPS} alpha=${ALPHA} w_type=${W_TYPE} gen_inst=${GEN_INST} ${EXTRA[*]} (job ${OAR_JOB_ID:-local})"

# =====================================================================
# Environnement
# =====================================================================

source ~/venvs/gurobi-135/bin/activate

# Un seul thread de calcul par processus worker
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# =====================================================================
# Appel au script Python
# =====================================================================

cd "$SCRIPT_DIR" || { echo "Dossier introuvable : $SCRIPT_DIR" >&2; exit 1; }
python3 -u ordered_opt.py \
    --n "$N" \
    --delta "$DELTA" \
    --eps "$EPS" \
    --alpha "$ALPHA" \
    --w-type "$W_TYPE" \
    --gen-inst "$GEN_INST" \
    --nb-instances "$NB_INSTANCES" \
    --time-limit "$TIME_LIMIT" \
    "${EXTRA[@]}"
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo "✅ Job terminé : Chen et al. n=${N} delta=${DELTA} eps=${EPS} alpha=${ALPHA}"
else
    echo "❌ Échec du script Python (code $STATUS)" >&2
fi
exit $STATUS
