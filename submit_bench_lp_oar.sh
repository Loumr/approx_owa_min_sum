#!/bin/bash
#OAR -l {host='big19'}/core=1,walltime=10:00:00
#OAR -O logs/bench_lp_%jobid%.out
#OAR -E logs/bench_lp_%jobid%.err

# =====================================================================
# bench_lp.py : Min-Lorenz v1/v2, seuils résolus par scipy ou par PL Gurobi
# Un job = une valeur de n. Un seul cœur réservé : les temps comparés ne
# doivent pas être perturbés par d'autres calculs du même job.
# =====================================================================
#
# Paramètres : n [options de bench_lp.py]
#
# Le dossier logs/ doit exister AVANT la soumission : mkdir -p logs
#
# 1. Mode direct (test rapide, sur la frontale ou en interactif) :
#    ./submit_bench_lp_oar.sh 40 --variants v2 --nb-instances 1
#
# 2. Mode OAR, un seul job :
#    oarsub -S "./submit_bench_lp_oar.sh 200 --variants v1 v2"
#
# 3. Mode OAR array (une ligne "n [options]" par job dans params_bench_lp.txt) :
#    oarsub -S ./submit_bench_lp_oar.sh --array-param-file params_bench_lp.txt
#
#    Exemple de params_bench_lp.txt :
#      100
#      200
#      500 --variants v2
#      200 --families uniform heterogene 2_aff --nb-instances 5
#
# =====================================================================

# En mode array, OAR peut transmettre toute la ligne du fichier de paramètres en UN seul
# argument ("200 --variants v2") : on redécoupe les arguments en mots.
set -- $*
N=$1
shift
case "$N" in
    ''|*[!0-9]*)
        echo "Usage : $0 n [options de bench_lp.py]   (n entier, reçu : '$N')" >&2
        exit 1 ;;
esac

PROJECT_DIR=$HOME/projet_owa_min_sum
SCRIPT_DIR=$PROJECT_DIR/approx_owa_min_sum      # bench_lp.py et instance_generator.py
OUT_DIR=$PROJECT_DIR/results/bench_lp
mkdir -p "$OUT_DIR"
OUT_FILE=$OUT_DIR/bench_lp_n${N}_${OAR_JOB_ID:-local}.txt
OUT_CSV=$OUT_DIR/bench_lp_n${N}_${OAR_JOB_ID:-local}.csv

echo "[bench_lp] n=${N} options: $* (job ${OAR_JOB_ID:-local})"
if [ -n "$OAR_NODEFILE" ]; then
    echo "Cœurs alloués par OAR : $(wc -l < "$OAR_NODEFILE") sur $(sort -u "$OAR_NODEFILE" | tr '\n' ' ')"
fi

# =====================================================================
# Environnement (même que pour l'exact)
# =====================================================================

source ~/venvs/gurobi-135/bin/activate

export GUROBI_HOME=$HOME/gurobi/gurobi1300/linux64
export PATH=$GUROBI_HOME/bin:$PATH
export LD_LIBRARY_PATH=$GUROBI_HOME/lib:$LD_LIBRARY_PATH
export GRB_LICENSE_FILE=$HOME/gurobi_licenses/big19.lic

# Un seul thread : scipy et Gurobi sont comparés à armes égales
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# =====================================================================
# Appel au script Python (sortie ET erreurs copiées dans OUT_FILE)
# =====================================================================

cd "$SCRIPT_DIR" || { echo "Dossier introuvable : $SCRIPT_DIR" | tee "$OUT_FILE" >&2; exit 1; }
for f in bench_lp.py instance_generator.py; do
    [ -f "$f" ] || { echo "Fichier manquant dans $SCRIPT_DIR : $f" | tee "$OUT_FILE" >&2; exit 1; }
done
echo "# bench_lp n=${N} $* ($(date), job ${OAR_JOB_ID:-local}, $(hostname))" > "$OUT_FILE"
python3 -u bench_lp.py "$N" "$@" --out-csv "$OUT_CSV" 2>&1 | tee -a "$OUT_FILE"
STATUS=${PIPESTATUS[0]}

if [ $STATUS -eq 0 ]; then
    echo "✅ Terminé : résultats dans $OUT_CSV (et le journal dans $OUT_FILE)"
else
    echo "❌ Échec du script Python (code $STATUS)" >&2
fi
exit $STATUS
