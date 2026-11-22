#!/usr/bin/env bash
# Start f1_train_* notebooks headless, all at the same time, one log per notebook.
# Run it inside tmux, from the folder that holds the notebooks:
#
#   bash run_parallel.sh                         # every f1_train_*.ipynb here
#   bash run_parallel.sh f1_train_L3_*.ipynb     # only some
#
# JUPYTER=/path/to/venv/bin/jupyter  picks the jupyter (and so the Python) to use.
# KERNEL=<name>                      runs with that Jupyter kernel instead of the notebook's own.
# Progress: tail -f final_runs/<run>/train.log  (or logs/<notebook>.log for errors).
# When every run has finished, run f9_bench_compare.ipynb with the GPU to itself.
set -euo pipefail
JUPYTER=${JUPYTER:-jupyter}
mkdir -p logs
nbs=("$@")
[ ${#nbs[@]} -eq 0 ] && nbs=(f1_train_*.ipynb)
extra=()
[ -n "${KERNEL:-}" ] && extra+=(--ExecutePreprocessor.kernel_name="$KERNEL")
for nb in "${nbs[@]}"; do
  base=${nb%.ipynb}
  [[ $base == *.out ]] && continue
  nohup "$JUPYTER" nbconvert --to notebook --execute "$nb" --output "$base.out.ipynb" \
      --ExecutePreprocessor.timeout=-1 ${extra[@]+"${extra[@]}"} > "logs/$base.log" 2>&1 &
  echo "started $nb (pid $!) -> logs/$base.log"
done
echo "all started; they keep running if this shell closes."
