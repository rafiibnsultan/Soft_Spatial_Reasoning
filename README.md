# Soft Spatial Reasoning

> **Soft Spatial Reasoning**

> Rafi Ibn Sultan, Md. Sajid Alam Chowdhury, Saleh Zare Zade, Chengyin Li, Prashant Khanduri, Marco Brocanelli, Dongxiao Zhu  
> Accepted at **ICLR 2027**

**Soft Spatial Reasoning** is a post-training framework that enables vision-language models to reason with adaptive continuous intermediate states on spatial tasks.

## Abstract

Large Vision-Language Models (LVLMs) commonly perform spatial reasoning through chain-of-thought, encoding intermediate reasoning as autoregressive sequences of discrete language tokens. This hard thinking requires committing to a single token at each step, even when the correct spatial interpretation remains uncertain. We propose **Soft Spatial Reasoning**, a post-training framework that introduces soft thinking for spatial tasks in LVLMs. At each intermediate reasoning step, the model forms a continuous soft state by mixing token embeddings rather than selecting a single token, allowing multiple candidate continuations to influence the next step.

The degree of softness can vary across reasoning steps. **AdaptSoft** uses the current hidden state and predictive uncertainty to set the temperature of each soft state. We train the controller with **gradient-alignment learning**, which provides step-specific supervision without requiring intermediate reasoning annotations.

## Architecture

![Soft Spatial Reasoning overview](figures/figure2.png)

Soft thinking carries multiple candidate continuations through the reasoning trace, then switches to discrete generation for the final answer. AdaptSoft controls the token-mixture temperature using the current reasoning state and predictive uncertainty.

![Gradient-alignment learning](figures/figure3.png)

![Adaptive temperature example](figures/figure4.png)

## Repository structure

```text
adaptsoft/                       Controller, training integration, and reward
adaptsoft_omnispatial_train.py   OmniSpatial training entry point
engine/                          Modified verl and SGLang engine files
figures/                         Paper figures
requirements.txt                 Python dependencies
```

## Setup

Install the dependencies in a Python environment:

```bash
pip install -r requirements.txt
```

The training code also requires the modified engine files in `engine/` to replace their counterparts in the installed `verl==0.8.0` and `sglang==0.5.12` packages. See [engine/README.md](engine/README.md) for the exact file mappings.

## Data

Prepare verl-compatible parquet files with the columns `data_source`, `prompt`, `images`, `ability`, `reward_model`, and `extra_info`. The `reward_model` field contains `{"style": "rule", "ground_truth": "<A-D>"}`; `extra_info` contains `index`, `question`, `options`, `answer`, `task_type`, and `sub_task_type`. Use one image per row, capped at `128 * 28 * 28` pixels.

## Training

The supplied configuration uses one node with eight 80 GB GPUs:

```bash
python adaptsoft_omnispatial_train.py \
  --model_name_or_path Qwen/Qwen3-VL-8B-Thinking \
  --train_file /path/to/OmniSpatial/train.parquet \
  --test_file /path/to/OmniSpatial/test.parquet \
  --output_dir /path/to/checkpoints/adaptsoft \
  --total_steps 200 \
  --num_generations 8
```

Checkpoints are saved under `<output_dir>/global_step_<N>/`, with the sharded policy in `actor/` and the controller in `adaptsoft_controller.pt`. Additional arguments are forwarded to `verl.trainer.main_ppo`.

For fixed-temperature soft thinking, add `--adaptive_temperature False`. For discrete GRPO, add `+actor_rollout_ref.rollout.enable_soft_thinking=False`.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{sultan2027softspatialreasoning,
	title={Soft Spatial Reasoning},
	author={Sultan, Rafi Ibn and Chowdhury, Md. Sajid Alam and Zare Zade, Saleh and Li, Chengyin and Khanduri, Prashant and Brocanelli, Marco and Zhu, Dongxiao},
	booktitle={International Conference on Learning Representations},
	year={2027}
}
```
