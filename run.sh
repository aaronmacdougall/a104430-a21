#!/usr/bin/env bash
# usage: ./run.sh n stage1_target [apgpu|apgpu_low]
set -euo pipefail
cd "$(dirname "$0")"
n=$1; target=$2; prog=${3:-apgpu}
gpus=${GPUS:-$(nvidia-smi --list-gpus | wc -l)}
[ -x "$prog" ] || nvcc -O3 -std=c++17 -o "$prog" "$prog.cu"
mkdir -p runs; pre="runs/$prog.n$n"
pids=()
for ((g = 0; g < gpus; g++)); do
  "./$prog" "$n" "$target" "$g" "$gpus" "$pre" > "$pre.gpu$g.out" 2> "$pre.gpu$g.log" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
cat "$pre".gpu*.out
awk -v n="$n" '{b=$0; sub(/.*sum=/,""); s+=$1; sub(/.*base=/,"",b); split(b,x," "); base=x[1]} END {printf "a(%d) = %.0f\n", n, s+base}' "$pre".gpu*.out
