#!/bin/bash
#SBATCH --job-name=tac_probe
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --gres=gpu:nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/gpu_probe_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/gpu_probe_%j.err

set -euxo pipefail

hostname
date
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
timeout 20 nvidia-smi -L || echo "NVIDIASMI_FAIL"

mkdir -p /lamport/makkapakka/jiajunlu/TacSpike_Dataset_probe
echo ok > /lamport/makkapakka/jiajunlu/TacSpike_Dataset_probe/write_test.txt
cat /lamport/makkapakka/jiajunlu/TacSpike_Dataset_probe/write_test.txt
rm -f /lamport/makkapakka/jiajunlu/TacSpike_Dataset_probe/write_test.txt
rmdir /lamport/makkapakka/jiajunlu/TacSpike_Dataset_probe || true
