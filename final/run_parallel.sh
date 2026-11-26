#!/usr/bin/env bash
# Run f1_train_* (or any given) notebooks headless on ONE GPU, at most MAX_JOBS at a time, one log
# per notebook. Run it inside tmux (the scheduler loop must stay alive while jobs are queued), from
# the folder that holds the notebooks:
#
#   bash run_parallel.sh                           # every f1_train_*.ipynb here, on GPU 0
#   FORCE_GPU=1 bash run_parallel.sh f2_prune_*.ipynb
#   MAX_JOBS=0 bash run_parallel.sh                # 0 = start all at once (old behaviour)
#
# FORCE_GPU=<id>   the single GPU every notebook uses (default 0). The shared server rule is GPU 0 OR
#                  GPU 1, never both, so a comma-separated list is refused.
# MAX_JOBS=<n>     runs sharing the GPU at once (default 3; each needs ~4-6 GB GPU memory, 1 CPU core).
# JUPYTER=/path/to/venv/bin/jupyter  picks the jupyter (and so the Python) to use.
# KERNEL=<name>                      runs with that Jupyter kernel instead of the notebook's own.
# Progress: tail -f final_runs/<run>/train.log  (or logs/<notebook>.log for errors).
# When every run has finished, run f9_bench_compare.ipynb with the GPU to itself.
set -euo pipefail
JUPYTER=${JUPYTER:-jupyter}
export FORCE_GPU=${FORCE_GPU:-0}
MAX_JOBS=${MAX_JOBS:-3}
if [[ $FORCE_GPU == *,* ]]; then
  echo "FORCE_GPU=$FORCE_GPU: use one GPU (never both)" >&2; exit 1
fi
mkdir -p logs
nbs=("$@")
[ ${#nbs[@]} -eq 0 ] && nbs=(f1_train_*.ipynb)
extra=()
[ -n "${KERNEL:-}" ] && extra+=(--ExecutePreprocessor.kernel_name="$KERNEL")
echo "GPU $FORCE_GPU, at most ${MAX_JOBS/#0/all} jobs at a time"
for nb in "${nbs[@]}"; do
  base=${nb%.ipynb}
  [[ $base == *.out ]] && continue
  if [ "$MAX_JOBS" -gt 0 ]; then
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_JOBS" ]; do wait -n || true; done
  fi
  nohup "$JUPYTER" nbconvert --to notebook --execute "$nb" --output "$base.out.ipynb" \
      --ExecutePreprocessor.timeout=-1 ${extra[@]+"${extra[@]}"} > "logs/$base.log" 2>&1 &
  echo "$(date +%H:%M) started $nb (pid $!) -> logs/$base.log"
done
if [ "$MAX_JOBS" -gt 0 ]; then
  wait || true
  echo "$(date +%H:%M) all finished; check logs/ for failures."
else
  echo "all started; they keep running if this shell closes."
fi
