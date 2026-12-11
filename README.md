# BEV-VLM: Spatial Chain-of-Thought over GaussianCar BEV features

A pre-extracted Bird's-Eye-View feature map from GaussianCar (`features_fused`, `[128, 200, 200]`, 100 m × 100 m at 0.5 m) goes through a trainable grid projector into 64 visual tokens. The tokens are injected into `Qwen/Qwen2.5-3B-Instruct`, fine-tuned with LoRA.

Research question: does the LLM actually use the map, and how do we make it?
- **Grounding tests.** Every evaluation runs three times on the same questions: with the real map, with another scene's map (`shuffle`) and with an all-zero map (`blind`). A model that uses the map must lose accuracy in the last two.
- **Spatial Chain-of-Thought.** Before answering, the model lists the objects it reads from the map (class, x/y in metres, status), then gives the answer. The list is generated from nuScenes ground-truth boxes for training and is scored against them at test time (object F1 within 2 m).

```
<scene>
car 12 5 parked
car 18 9 moving
</scene>
Answer: 2
```

Benchmarks: DriveLM-nuScenes, with object tags converted from camera pixels to ego-frame metres (main), and NuScenes-QA, full official val, 83,337 questions (secondary).

## Code map

| Path | What |
|---|---|
| `bev_vqa/models/projector.py` | `GridProjector` (S×S patch grid, ego-metric positions) and the legacy pooled projectors |
| `bev_vqa/models/vlm.py` | `<\|bev\|>` token injection, LoRA, self-describing checkpoints (`config.json`, strict loading) |
| `bev_vqa/data/qa_train.py` | Training data for the unified trainer |
| `bev_vqa/data/spatial_cot.py` | Scene-list target: format, parse, system prompts |
| `bev_vqa/data/drivelm_ego.py` | DriveLM pixel tags → ego-frame tags `<cN,x,y>` |
| `bev_vqa/utils/nuscenes_gt.py` | nuScenes boxes in the ego frame |
| `bev_vqa/evaluation/nuscenes_qa.py` | Full-split NuScenes-QA eval, real/shuffle/blind |
| `bev_vqa/evaluation/drivelm.py` | DriveLM eval: BLEU/ROUGE/CIDEr/METEOR, token F1, tag F1 |
| `bev_vqa/evaluation/cot_grounding.py` | Object F1 / position error of the generated scene list |
| `scripts/train.py` | Unified trainer (`--task nuscenes_qa\|drivelm`, `--cot none\|relevant\|all`, `--blind`) |
| `scripts/evaluate_nuscenes_qa.py`, `scripts/evaluate_drivelm.py`, `scripts/judge_drivelm.py` | Evaluation and open LLM judge |
| `scripts/probe_bev_features.py` | Linear probes and GT-box overlays on the raw BEV features |
| `scripts/build_spatial_cot.py`, `scripts/build_drivelm_ego.py`, `scripts/make_scene_split.py` | Data preparation |
| `outputs/fullval/`, `outputs/drivelm/`, `outputs/probes/` | JSON reports of every reported number |
| `docs/RICOSTRUZIONE_RICERCA.md` | Audit of the earlier results (Italian) |

## Setup

```bash
uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev]"
export BEV_VQA_BEV_DIR=/path/to/bev_features            # <sample_token>.pt under train/ and val/
export BEV_VQA_DATASETS_DIR=/path/to/vqa_datasets/unified
pytest tests/ -v
```

## Train and evaluate

```bash
# NuScenes-QA
python scripts/train.py --output-dir checkpoints/C --grid 8 --cot relevant
python scripts/evaluate_nuscenes_qa.py --checkpoint checkpoints/C/best_model

# DriveLM (ego tags)
python scripts/train.py --task drivelm --output-dir checkpoints/DL_C --cot all
python scripts/evaluate_drivelm.py --checkpoint checkpoints/DL_C/best_model --report-path outputs/drivelm/DL_C.json
python scripts/judge_drivelm.py --report-path outputs/drivelm/DL_C.json --judge-model Qwen/Qwen2.5-14B-Instruct
```

On the RobeSafe HPC the same steps run in Docker through the `Makefile`: `make train GPU_ID=0 RUN=<run> ARGS="..."`, `make eval RUN=<run>`, `make eval-dlm RUN=<run>`, `make judge-dlm RUN=<run>`.

## Current results (seed 42, Qwen2.5-3B, 8×8 grid, 1 epoch)

NuScenes-QA, full official val (83,337 questions), exact-match accuracy:

| Run | CoT | Map in training | Real map | Other scene's map | Empty map |
|---|---|---|---|---|---|
| A | no | yes | 52.95 | 53.00 | 52.96 |
| B | no | no | 55.41 | – | – |
| C | yes | yes | 57.82 | 49.89 | 50.21 |
| E | yes | no | 51.70 | – | – |

DriveLM-ego val (400 frames, 36,801 questions), Qwen2.5-14B judge score (0–100):

| Run | CoT | Map in training | Real map | Other scene's map | Empty map | Tag F1 @ 2 m |
|---|---|---|---|---|---|---|
| DL_A | no | yes | 67.0 | 66.7 | 66.2 | 0.05 |
| DL_B | no | no | 66.8 | – | – | 0.05 |
| DL_C | yes | yes | 71.1 | 62.4 | 61.1 | 0.33 |
| DL_D | yes | no | 64.7 | – | – | 0.05 |

Caveats:
- The DriveLM val comes from nuScenes train scenes, which GaussianCar was trained on, so its absolute numbers are optimistic.
- Our DriveLM numbers are not comparable with published ones: different split, tags in metres, `nltk` METEOR and an open judge.
