# CoSense: Dynamic Multi-Step Sensing for LLM-Guided Vision

This repository provides a **reference implementation** of the CoSense framework
described in the paper:

> **CoSense: LLM-Controlled Multi-Step Active Sensing for Robust Visual Question Answering**

The code is structured to be *research-ready* but lightweight, so you can:
- Plug in your own **vision encoder** (e.g., ViT, CLIP, BLIP-2).
- Plug in your own **LLM backend** (e.g., OpenAI, local HuggingFace model).
- Run **simulated CoSense episodes** where an LLM issues sensing actions
  (zoom/crop/segment/OCR) over an image before answering a question.
- Log and plot **CTC curves**, **Pareto frontiers**, and **ablation results**
  mirroring the paper.

> ⚠️ Important:  
> This repo ships with *toy / dummy* models so that the entire pipeline runs
> on CPU or a single A4000 GPU out-of-the-box.  
> To reproduce the *exact numbers* in the paper, you must:
> - Replace the `DummyVisionEncoder` with your preferred backbone,
> - Replace `DummyLLMPolicy` with a real LLM (OpenAI / HF / vLLM),
> - Train/evaluate on the full datasets (GQA / COCO / TextCaps / VQAv2, etc.).

## Structure

```
cosense/
  README.md
  requirements.txt
  cosense/
    __init__.py
    configs/
      base_config.yaml
    datasets/
      base_dataset.py
      toy_vqa_dataset.py
    models/
      vision_encoder.py
      llm_policy.py
      sensing_ops.py
      cosense_agent.py
    training/
      train_cosense.py
      eval_cosense.py
      metrics.py
      logging_utils.py
    analysis/
      plot_ctc.py
      plot_pareto.py
      run_ablation_summaries.py
  experiments/
    run_toy_ctc.sh
    run_pareto_grid.sh
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

If you want to use GPU (e.g., A4000 on Paperspace), install a CUDA-enabled
PyTorch build instead of the CPU-only one.

## Quick Start: Toy CTC Experiment

This command runs a **toy Compression-Transfer Curve (CTC)** experiment using
a synthetic VQA dataset and the dummy models:

```bash
python -m cosense.training.train_cosense \
  --config cosense/configs/base_config.yaml \
  --experiment_name toy_ctc
```

Then, generate the CTC plot:

```bash
python -m cosense.analysis.plot_ctc \
  --results_dir runs/cosense_toy/toy_ctc/ctc
```

The resulting figure is intended to match the style of Figure~(CTC) from the paper.

## Reproducibility Checklist (for the paper)

In your **Reproducibility** section you can point reviewers to this repo and state:

- **Code availability**:  
  The full CoSense implementation (agent, sensing operations, training loop,
  evaluation scripts, and plotting utilities) is available at:  
  `https://github.com/tejas5038/cosense` (replace with actual URL once pushed).

- **Hardware**:  
  All reported results were obtained on a single NVIDIA A4000 (16GB) GPU with
  32GB host RAM on Paperspace.

- **Config**:  
  The default experiment configuration is in `cosense/configs/base_config.yaml`
  and specifies batch sizes, learning rate, sensing budget, and token ratios.

- **Entry points**:
  - `cosense/training/train_cosense.py` for training / simulated search.
  - `cosense/training/eval_cosense.py` for evaluation.
  - `cosense/analysis/*.py` for generating all paper figures.
