#!/bin/bash
# Jobscript of the calculations (pw.x, pp.x) of the tutorial: resources and environment only.
# The program copies it for every group of jobs, adds the line that starts the worker, and
# submits it with the walltime of the step (no --time here). Replace everything marked <...>
# and check the lines that follow against your machine.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4        # with run_command of config.toml: mpirun -np 4
#SBATCH --cpus-per-task=8          # with OMP_NUM_THREADS=8
#SBATCH --exclusive
#SBATCH --gres=gpu:4               # a GPU build of QE; remove the line for a CPU build
#SBATCH -A <account>
#SBATCH -p <partition>
#SBATCH --job-name=Ni
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

export OMP_NUM_THREADS=8
export OMP_PLACES=cores
export OMP_PROC_BIND=close

module purge
module load <quantum-espresso>

source <path-to-the-environment>/bin/activate
