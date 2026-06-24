#!/bin/bash
#SBATCH --job-name=tac_count_evt
#SBATCH --partition=makkapakka
#SBATCH --nodelist=makkapakka03
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/count_v2e_events_%j.out
#SBATCH --error=/capsule/home/jiajunlu/work/TacSpike_Dataset/fics_jobs/count_v2e_events_%j.err

set -euxo pipefail

ROOT=/lamport/makkapakka/jiajunlu/TacSpike_Dataset
cd "$ROOT"
source /capsule/home/jiajunlu/miniconda3/etc/profile.d/conda.sh
conda activate a100-torch

python - <<'PY'
from pathlib import Path
import h5py

roots = {
    "tacbench": Path("/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/tacbench_t2_events"),
    "touchgo": Path("/lamport/makkapakka/jiajunlu/TacSpike_Dataset/data_intermediate_v2e_1khz/touchgo_events"),
}
for name, root in roots.items():
    paths = sorted(root.glob("*/events.h5"))
    failed = root / "_failed_sequences.txt"
    print("DATASET", name)
    print("root", root)
    print("num_event_files", len(paths))
    print("failed_exists", failed.exists())
    if failed.exists():
        print(failed.read_text(errors="replace")[:2000])
    total = 0
    empty = 0
    sources = {}
    for p in paths:
        with h5py.File(p, "r") as h5:
            n = int(h5["events/t"].shape[0])
            total += n
            empty += int(n == 0)
            src = str(h5.attrs.get("event_source", ""))
            sources[src] = sources.get(src, 0) + 1
    print("total_events", total)
    print("empty_event_files", empty)
    print("sources", sources)
PY
