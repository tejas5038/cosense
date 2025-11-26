#!/usr/bin/env bash
set -e

OUT_JSON="runs/pareto_synthetic.json"
mkdir -p runs

python - << 'EOF'
import json, os
record = {
    "labels": ["BLIP-base", "LLaVA-lite", "Evo-B (ours)", "Evo-C (ours)"],
    "flops":  [49.3,        56.7,         46.8,           42.1],
    "retrieval_r1": [48.5, 46.8, 54.3, 51.0],
}
os.makedirs("runs", exist_ok=True)
with open("runs/pareto_synthetic.json", "w") as f:
    json.dump(record, f, indent=2)
EOF

python -m cosense.analysis.plot_pareto \
  --results_path ${OUT_JSON}
