# CoSense: Dynamic Multi-Step Sensing for LLM-Guided Vision

A research reference implementation of **CoSense: LLM-Controlled Multi-Step Active Sensing for Robust Visual Question Answering**.

CoSense explores a simple idea: instead of forcing a vision-language system to answer from a single static image representation, an LLM-guided agent can request additional sensing operations—such as crop, zoom, segmentation, or OCR—before producing its final answer.

## What this repository includes

- modular **vision encoder** interface
- pluggable **LLM policy** interface
- sensing actions such as **zoom, crop, segmentation, and OCR**
- simulated multi-step CoSense episodes
- training and evaluation entry points
- utilities for **CTC curves**, **Pareto frontiers**, and ablation analysis
- lightweight toy components so the pipeline can run without a large model stack

## Research-oriented design

The code is intentionally modular so individual components can be replaced with stronger backends, including:

- vision encoders such as ViT, CLIP, or BLIP-2
- local or hosted LLM backends
- full-scale VQA and multimodal datasets
- alternative sensing policies and budget constraints

> **Reference implementation:** the repository ships with toy/dummy model components so the complete pipeline can run on modest hardware. Reproducing full research results requires replacing those components with the intended model and dataset configuration.

## Repository structure

```text
cosense/
├── requirements.txt
├── cosense/
│   ├── configs/
│   │   └── base_config.yaml
│   ├── datasets/
│   │   ├── base_dataset.py
│   │   └── toy_vqa_dataset.py
│   ├── models/
│   │   ├── vision_encoder.py
│   │   ├── llm_policy.py
│   │   ├── sensing_ops.py
│   │   └── cosense_agent.py
│   ├── training/
│   │   ├── train_cosense.py
│   │   ├── eval_cosense.py
│   │   ├── metrics.py
│   │   └── logging_utils.py
│   └── analysis/
│       ├── plot_ctc.py
│       ├── plot_pareto.py
│       └── run_ablation_summaries.py
└── experiments/
    ├── run_toy_ctc.sh
    └── run_pareto_grid.sh
```

## Installation

```bash
git clone https://github.com/tejas5038/cosense.git
cd cosense

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```powershell
.venv\Scripts\activate
```

For GPU experiments, install the PyTorch build appropriate for your CUDA environment.

## Run a toy CTC experiment

```bash
python -m cosense.training.train_cosense \
  --config cosense/configs/base_config.yaml \
  --experiment_name toy_ctc
```

Generate the corresponding CTC plot:

```bash
python -m cosense.analysis.plot_ctc \
  --results_dir runs/cosense_toy/toy_ctc/ctc
```

## Main entry points

| Purpose | Entry point |
|---|---|
| Training / simulated search | `cosense/training/train_cosense.py` |
| Evaluation | `cosense/training/eval_cosense.py` |
| Experiment configuration | `cosense/configs/base_config.yaml` |
| Analysis and figures | `cosense/analysis/` |

## Reproducibility

The public reference implementation is available at:

**https://github.com/tejas5038/cosense**

The repository includes the agent logic, sensing operations, training/evaluation workflow, experiment configuration, and plotting utilities needed to inspect and extend the approach.

## Author

**Tejas Pravinbhai Patel**  
AI, distributed systems, and cloud engineering  
GitHub: [@tejas5038](https://github.com/tejas5038)
