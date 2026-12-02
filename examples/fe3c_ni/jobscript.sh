#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH -A <nome_progetto>
#SBATCH -p boost_usr_prod      # partizione
#SBATCH --job-name=<nome_job>
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close

module purge
module load profile/chem-phys
module load quantum-espresso/7.2--openmpi--4.1.4--nvhpc--23.1-openblas-cuda-11.8

source /path/to/your/virtualenv/bin/activate
