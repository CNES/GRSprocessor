#!/bin/bash
# Execute a notebook in place (nbconvert) inside a memory-capped systemd user scope, so that a notebook
# exceeding its cap is OOM-killed alone (kernel included) instead of pushing the session into systemd-oomd
# territory, which kills the largest app (e.g. PyCharm).
#
# Usage: ./run_nb.sh notebook.ipynb [timeout_s]
# Env:   NB_MEM_MAX (hard cap, default 16G; 0 = no cap), NB_SWAP_MAX (default 512M),
#        NB_KERNEL (default py12), NB_PY (python env, default ~/anaconda3/envs/py12)
set -uo pipefail

nb=${1:?usage: run_nb.sh notebook.ipynb [timeout_s]}
tmo=${2:-2400}
mem=${NB_MEM_MAX:-16G}
swap=${NB_SWAP_MAX:-512M}
kernel=${NB_KERNEL:-py12}
env=${NB_PY:-$HOME/anaconda3/envs/py12}

cd "$(dirname "$nb")" || exit 1
nb=$(basename "$nb")
cmd=(timeout "$tmo" "$env/bin/jupyter" nbconvert --to notebook --execute --inplace
     --ExecutePreprocessor.timeout="$tmo" --ExecutePreprocessor.kernel_name="$kernel" "$nb")

if [[ $mem == 0 ]] || ! command -v systemd-run >/dev/null; then
    echo "running $nb without memory cap"
    "${cmd[@]}"; exit $?
fi

unit="nb-$(basename "$nb" .ipynb | tr -c 'A-Za-z0-9.-' '-' | sed 's/-*$//')-$$"
echo "running $nb in scope $unit (MemoryMax=$mem, MemorySwapMax=$swap, timeout ${tmo}s)"
systemd-run --user --scope --quiet --collect --unit="$unit" \
    -p MemoryMax="$mem" -p MemorySwapMax="$swap" -p OOMPolicy=kill -- "${cmd[@]}"
rc=$?
case $rc in
    0)   echo "ok" ;;
    124) echo "timeout after ${tmo}s" ;;
    137) echo "killed: likely over the $mem memory cap, rerun with a higher NB_MEM_MAX" ;;
    *)   echo "exit $rc" ;;
esac
exit $rc
