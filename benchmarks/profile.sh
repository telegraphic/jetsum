#!/usr/bin/env bash
# Profile one benchmark case with NVIDIA's tools, waiting for other compute jobs to leave the GPU.
#
#   pixi run -e gpu bash benchmarks/profile.sh [case]
#
# 1. Nsight Systems: timeline and time per kernel. Works for any user.
# 2. Nsight Compute: memory throughput, cache hit rates and occupancy of each kernel. Reading
#    these counters needs root unless the driver allows it for everyone:
#    https://developer.nvidia.com/ERR_NVGPUCTRPERM
set -euo pipefail
cd "$(dirname "$0")/.."
case=${1:-frb_paper}
out=benchmarks/results
mkdir -p "$out"
NSYS=$(command -v nsys || echo /usr/local/cuda/bin/nsys)
NCU=$(command -v ncu || echo /usr/local/cuda/bin/ncu)

python benchmarks/quiet_gpu.py --tries 8 "$NSYS" profile --trace=cuda,nvtx --force-overwrite=true -o "$out/$case" \
    python benchmarks/profile_target.py "$case"
"$NSYS" stats --force-export=true --report nvtx_kern_sum --format csv --output - "$out/$case.nsys-rep" | tee "$out/$case.kernels.csv"

echo "--- Nsight Compute"
"$NCU" --nvtx --nvtx-include "planned/" --launch-count 12 --csv \
    --metrics sm__sass_inst_executed.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_srcunit_tex_lookup_hit.sum,lts__t_sectors_srcunit_tex.sum,gpu__time_duration.sum \
    python benchmarks/profile_target.py "$case" > "$out/$case.ncu.csv" 2> "$out/$case.ncu.log" \
    && tail -n 15 "$out/$case.ncu.csv" \
    || { echo "ncu could not read the hardware counters:"; grep -hE "ERR_|==ERROR==" "$out/$case.ncu.csv" "$out/$case.ncu.log" | head -3; }
