#!/bin/bash
# Jobscript of the analyses (match, plotpes, plotpes_scf, shear) of the tutorial: they run
# Python only, so no QE module and fewer resources than the calculations. The program
# copies it, adds the line that starts the analysis, and submits it with the walltime of the
# step (no --time here). Replace everything marked <...>. A QoS here would hold for every
# analysis: give a short queue in the submit_options of the steps that fit in it.
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --gres=gpu:1               # only where the partition asks for a GPU on every job
#SBATCH -A <account>
#SBATCH -p <partition>
#SBATCH --job-name=Ni
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

module purge

source <path-to-the-environment>/bin/activate
