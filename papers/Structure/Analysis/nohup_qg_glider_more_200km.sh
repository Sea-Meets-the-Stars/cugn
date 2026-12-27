#!/bin/bash
# More gliders (how_big_long_gliders.md, Coding prompt 7): n = 20, 30, 50
# gliders, L = 200 km, T = 100 d ... 3 yr, 10 processes, in the background.
# Log: Outputs/qg_glider_more_200km_run.log (appended); stdout/stderr:
# Outputs/qg_glider_more_200km_run.out
# Output: $OS_DATA/QG/GliderSF/n{n}/qg_glider_sf_L200km_T{T}d.nc (existing files skipped)
cd /home/xavier/Oceanography/python/cugn/papers/Structure/Analysis
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ocean14
nohup python py/qg_glider_more.py run --L 200 --nproc 10 > Outputs/qg_glider_more_200km_run.out 2>&1 &
echo "launched pid $!"
