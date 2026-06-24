#!/bin/bash
#SBATCH --job-name=tac_sync
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/sync_scripts_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/sync_scripts_%j.err

set -euxo pipefail

SRC=/capsule/home/jiajunlu/work/TacSpike_Dataset
DST=/lamport/makkapakka/jiajunlu/TacSpike_Dataset

hostname
date
mkdir -p "$DST"
cp -a "$SRC/scripts" "$DST/"
cp -a "$SRC/spiketac_dataset" "$DST/"
cp -a "$SRC/docs" "$DST/"
cp -a "$SRC/configs" "$DST/"
