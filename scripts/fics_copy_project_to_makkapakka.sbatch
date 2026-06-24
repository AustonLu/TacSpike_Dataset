#!/bin/bash
#SBATCH --job-name=tac_copy
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/copy_project_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/copy_project_%j.err

set -euxo pipefail

SRC=/capsule/home/jiajunlu/work/TacSpike_Dataset
DST=/lamport/makkapakka/jiajunlu/TacSpike_Dataset

hostname
date
mkdir -p "$DST"

cp -a "$SRC/scripts" "$DST/"
cp -a "$SRC/spiketac_dataset" "$DST/"
cp -a "$SRC/configs" "$DST/"
cp -a "$SRC/docs" "$DST/"
cp -a "$SRC/requirements.txt" "$DST/"
cp -a "$SRC/environment.yml" "$DST/"
mkdir -p "$DST/external"
cp -a "$SRC/external/v2e" "$DST/external/"

find "$DST" -maxdepth 2 -type d | sort | head -80
ls -lh "$DST/external/v2e/input/SuperSloMo39.ckpt"
