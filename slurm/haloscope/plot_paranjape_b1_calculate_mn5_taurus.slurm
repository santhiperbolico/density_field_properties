#!/bin/bash
#SBATCH -A 16cores
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --job-name=paranjape_b1_mn5
#SBATCH --error=output/tidal_mn5/haloscope/paranjape_b1_calculate_mn5.log
#SBATCH --output=output/tidal_mn5/haloscope/paranjape_b1_calculate_mn5.out
#SBATCH --partition=all
#SBATCH --exclude=epi
#SBATCH --time=12:00:00

set -euo pipefail
cd /home/arnes/santiago_arranz/density_field_properties

export OMP_NUM_THREADS=16
export MPLBACKEND=Agg
export PYTHONPATH=/home/arnes/santiago_arranz/density_field_properties/src
export CONFIG_PATH=config/pipeline_haloscope_template.json
source /home/arnes/miniconda3/etc/profile.d/conda.sh
conda activate density_field_properties

mkdir -p output/tidal_mn5/haloscope

echo "[INFO] [$(date '+%Y-%m-%d %H:%M:%S')] Paranjape b1 scatter (edit scripts/paranjape_b1_calculate.py config ifneeded)"

srun python scripts/plot_paranjape_b1_scatter.py --config $CONFIG_PATH

echo "[INFO] [$(date '+%Y-%m-%d %H:%M:%S')] Done. Figure: output/tidal_mn5/haloscope/paranjape_b1_vs_mass.png"(base)
