#!/bin/bash
# Glider Level 0 (how_big_long_gliders.md, Coding prompt 2): all (L, T) cells,
# 10 processes, in the background. Log: Outputs/qg_glider_sf_run.log
# Output: $OS_DATA/QG/GliderSF/qg_glider_sf_L{L}km_T{T}d.nc (existing files skipped)
cd /home/xavier/Oceanography/python/cugn/papers/Structure/Analysis
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ocean14
nohup python py/qg_glider_sf.py run --nproc 10 > Outputs/qg_glider_sf_run.log 2>&1 &
echo "launched pid $!"
