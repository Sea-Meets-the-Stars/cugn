#!/bin/bash
# Drifter Level 0 (qg_drifters.md, Execution prompt 3): 53 releases,
# 10 processes (one Julia each), in the background.
# Log: Outputs/qg_drifter_sf_run.log
# Output: $OS_DATA/QG/DrifterSF/qg_drifter_sf_r{r}.nc (existing files skipped)
cd /home/xavier/Oceanography/python/cugn/papers/Structure/Analysis
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ocean14
nohup python -W ignore py/qg_drifter_sf.py run --nproc 10 > Outputs/qg_drifter_sf_run.log 2>&1 &
echo "launched pid $!"
