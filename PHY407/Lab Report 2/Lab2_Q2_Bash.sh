#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=40
#SBATCH --time 24:00:00
#SBATCH --output=Lab2_Q2_SciNet%j.txt

# Load required modules
module load StdEnv/2023 python/3.13.2 scipy-stack

# Run the Python script
python -u Lab2_Q2_SciNet.py
