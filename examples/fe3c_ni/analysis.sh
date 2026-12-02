#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH -A <nome_progetto> 
#SBATCH -p boost_usr_prod      # partizione
#SBATCH --qos=boost_qos_dbg    # commentare se non si vuole fare il debug
#SBATCH --job-name=<nome_job>
#SBATCH --output=job.%j.out
#SBATCH --error=job.%j.err

module purge

source path/to/your/virtualenv/bin/activate
