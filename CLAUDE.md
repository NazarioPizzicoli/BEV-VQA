# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

BEV-VLM: a pre-extracted Bird's-Eye-View feature map (`[128, 200, 200]`, 100m×100m at 0.5m) goes through a trainable projector into a small set of visual tokens. Those tokens are injected into `Qwen/Qwen2.5-3B-Instruct` (fp16, LoRA). The model is evaluated on NuScenes-QA (accuracy) and DriveLM (BLEU/CIDEr/ROUGE/METEOR, plus an optional LLM-as-a-judge). Code comments and log messages are partly in Italian and Spanish.

## Commands

Local dev uses a uv venv (Python 3.11): `uv venv --python 3.11 && source .venv/bin/activate && uv pip install -e ".[dev]"`.

```bash
pytest tests/ -v                                   # full suite
pytest tests/test_pos_embed.py -v                  # one file
pytest tests/test_pos_embed.py::test_name -v       # one test
python scripts/inference_interactive.py --mock --random --no-viz   # CLI smoke test, no model weights loaded
```

There is no linter or formatter configured.

Many tests skip on their own when they can't find what they need: the dataset JSONs, `checkpoints/sota/stage1/stage1_projector_best.pt`, the camera map cache, or ≥5 GB of free VRAM. Some tests load the real Qwen tokenizer or model from the HF cache. A pass on a clean machine therefore doesn't exercise the data or GPU paths.

Evaluation and training (these need a GPU, the data and the checkpoints):

```bash
python scripts/evaluate_nuscenes_qa.py --checkpoint <dir>                     # full split, real/shuffle/blind BEV
python scripts/evaluate_nuscenes_qa.py --checkpoint <dir> --subset-per-cat 20  # quick check, not for reported numbers
python scripts/evaluate_drivelm_nlg.py --checkpoint <dir> --num-samples 100
python scripts/train.py --output-dir checkpoints/<run> --grid 8 --cot {none,relevant,all} [--blind] [--dry-run] [--resume]
make train GPU_ID=0 RUN=<run> ARGS="..."    # same, in Docker on the HPC; make eval RUN=<run> evaluates best_model
python scripts/train.py --task drivelm --output-dir checkpoints/<run> --cot {none,all} [--blind]   # DriveLM (ego tags)
python scripts/evaluate_drivelm.py --checkpoint <dir>/best_model --report-path outputs/drivelm/<run>.json
python scripts/judge_drivelm.py --report-path outputs/drivelm/<run>.json --judge-model Qwen/Qwen2.5-14B-Instruct
make eval-dlm RUN=<run>; make judge-dlm RUN=<run> [JUDGE=<hf model>]   # the same two steps in Docker
```

Data preparation and diagnostics:

```bash
python scripts/migrate_legacy_checkpoints.py checkpoints/      # add config.json to old checkpoints
python scripts/make_scene_split.py --input <unified>/nuscenes_qa_train.json --nuscenes-root ~/nuscenes
python scripts/build_drivelm_ego.py --drivelm-json <raw>/drivelm_official/v1_1_train_nus.json --nuscenes-root ~/nuscenes --out-dir <unified>
python scripts/make_scene_split.py --input <unified>/drivelm_ego_train.json --nuscenes-root ~/nuscenes
python scripts/build_spatial_cot.py --nuscenes-root ~/nuscenes --out <unified>/spatial_scenes_v1.0-trainval.json
python scripts/probe_bev_features.py --nuscenes-root ~/nuscenes [--checkpoint <dir>]
```

### Docker / RobeSafe HPC

- On the RobeSafe GPU server, the `Makefile` is the main entry point: `make build`, `make verify`, `make test`, `make train-dryrun`, `make train-{nuscenes,drivelm}-64`, `make eval-{drivelm,nuscenes}[-64]`, `make interactive[-64]`.
- Overridable variables: `GPU_ID`, `DATA_PATH` (default `/mnt/data/$USER`), `CONTAINER_SUFFIX`.
- The container runs as the host UID/GID. The repo is mounted at `~/workspace` and the data at `~/data`.
- The Dockerfile uses CUDA 12.9, Python 3.12 and torch cu128 (for Blackwell sm_120). The README still says CUDA 12.1 / PyTorch 2.4, which is out of date.
- `docker-compose.yml` defines the `bev-vlm`, `interactive` and `eval-drivelm` services. There is **no** `test` service, even though the README and GUIA_INICIO mention one.
- The Dockerfile's `ENTRYPOINT` is `bash -l -c`. `docker-entrypoint.sh` is not wired in, so flag forwarding such as `docker compose run interactive --interactive` will not work as documented.

## Data paths

`bev_vqa/utils/io.py:get_default_paths()` resolves every dataset path from these env vars:

- `BEV_VQA_BEV_DIR`: the folder of per-sample `<sample_token>.pt` files, each holding a `features_fused` key, under `train/` and `val/` subfolders.
- `BEV_VQA_DATASETS_DIR`: the unified JSONs `nuscenes_qa_{train,val}.json`, `drivelm_{train,val}.json` and `omnidrive_descriptions_*.json`.

If they are unset, the defaults are hardcoded paths on the author's machine (`/media/nazario.pizzicoli/Datos/...`, no longer mounted). On robesafe-107 set them to `/media/nazario.pizzicoli/Datos1/dataset/bev_features` and `/media/nazario.pizzicoli/Datos1/vqa_datasets/unified`; nuScenes v1.0-trainval tables are in `~/nuscenes`.

- The unified `nuscenes_qa_val.json` has 54,651 questions, not the 83,337 of the official val used in published tables.
- Model selection uses `nuscenes_qa_train_sub.json` / `nuscenes_qa_heldout.json` (35 train scenes held out, `make_scene_split.py`); the val split is only for final numbers.
- NuScenes-QA answers count **all** annotated objects, with no range or visibility limit. About 19% of objects lie outside the ±50 m BEV map, so part of the answers cannot be derived from it.

Some shell scripts (`scripts/train_drivelm_64.sh`) hardcode container paths instead. `checkpoints/` is git-ignored and is often a symlink.

## Architecture

**Token injection (`bev_vqa/models/vlm.py`).**
- The tokenizer gets an extra special token `<|bev|>` (`constants.BEV_TOKEN`). The dataset (`data/dataset.py:_prepare_sample`) puts `num_bev_tokens` copies of it at the start of the user turn, inside the Qwen chat template.
- `BEVVLM.prepare_multimodal_inputs` replaces the span from the first to the last `<|bev|>` with the projector's N output embeddings. It extends `attention_mask` to match, sets the labels for those positions to `-100`, and right-pads the batch again.
- Labels mask the whole prompt, so loss is computed on the answer and EOS only.

**Unified trainer (`scripts/train.py`, data in `data/qa_train.py`).**
- It is the training script for new experiments. It trains a `GridProjector` plus LoRA with plain token cross-entropy: no boost loss, and natural category order unless `--sampler balanced`.
- `--cot relevant|all` makes the target `<scene>…</scene>\nAnswer: …` from `spatial_scenes_v1.0-trainval.json`. `cot_mode` is stored in `config.json`, so evaluation picks the matching system prompt (`spatial_cot.system_prompt_for`), `max_new_tokens` and object-F1 scoring by itself.
- Model selection: generation on a per-category subset of `nuscenes_qa_official_heldout.json`. The result goes to `best_model/`; `last/` holds the resumable state.
- No DDP. With two GPUs, run two independent jobs.

**Training stages (`BEVVLM.set_stage`).**
- Stage 1 (`scripts/run_stage1_pretrain.py`) trains only the projector, on OmniDrive descriptions.
- Stage 2 trains the projector plus the LoRA weights. The scripts are `train_sota_nuscenes_boost.py`, `train_sota_drivelm_v2.py`, `run_stage2_grounded_vqa.py` and the ablation runners. They warm-start from `--stage1-projector` (`checkpoints/sota/stage1/stage1_projector_best.pt`).
- The projector stays in fp32; the LLM runs in fp16.

**Projector (`bev_vqa/models/projector.py`).**
- `build_projector(ProjectorConfig)` selects the architecture from `arch_type`. `grid` (`GridProjector`) is the new dense tokenizer: 200→50 conv stem, S×S patch grid, and `2d_ego_metric` positions computed from the verified grid orientation. The legacy pooled projectors are `multiscale_peak`, `dual_pooling`, `hybrid_sparse`, `question_aware` and `deeper_conv`.
- `question_aware` sets `requires_text=True`. It receives the embeddings of the full input, including the answer during training, so it leaks the answer: don't use it in experiments.
- The legacy `BaseProjector` pools to a `pool_shape` grid. `pos_embed_type` chooses between `2d_polar_metric`, `1d_learned`, `2d_cartesian_metric` and `2d_separable_learned`. Their metric coordinates do not follow the real map orientation.
- **BEV orientation:** in `features_fused`, row 0 is the far front and column 0 is the far left; ego frame x is forward and y is left. This was verified with linear probes (`scripts/probe_bev_features.py`).

**Checkpoints.**
- `save_checkpoint` writes `config.json` (the full `BEVVLMConfig`), `projector.pt` and `lora_adapters/`.
- `BEVVLM.from_checkpoint(dir)` rebuilds the model from `config.json`.
- `load_checkpoint` is strict by default: a wrong architecture, grid or missing file raises an error. Non-strict loading, with `pos_embed` interpolation, is only for the Stage 1 warm start.
- Old checkpoints get `config.json` from `scripts/migrate_legacy_checkpoints.py`, which detects their architecture exactly.

**DriveLM with ego-frame tags (main benchmark).**
- DriveLM-nuScenes names objects with camera tags `<c1,CAM_BACK,1088.3,497.5>` (a pixel). `data/drivelm_ego.py` projects every nuScenes 3D box into the tag's camera and matches it to DriveLM's `2d_bbox` (IoU ≥ 0.5, compatible category). The tag becomes `<c1,x,y>`: ego frame of the keyframe, metres, 0.5 m steps.
- About 96% of vehicles and 98% of pedestrians match. Traffic elements have no 3D box, so they keep only the camera, `<c3,CAM_FRONT>`.
- Files: `drivelm_ego_{train,val,train_sub,heldout}.json` and `drivelm_ego_tag_matches.json`. Val is the 400-frame, scene-disjoint split of the old unified `drivelm_val.json`. Every DriveLM frame comes from nuScenes **train** scenes; the official DriveLM val (799 frames, questions only, no answers) comes from nuScenes val.
- `evaluation/drivelm.py` reports, per question type, BLEU-4 / ROUGE-L / CIDEr / METEOR, token F1 and tag F1 at 2 m and 4 m, in the real / shuffle / blind modes.
- `scripts/judge_drivelm.py` scores the predictions with an open LLM and the verbatim DriveLM-challenge GPT-score prompt, with greedy decoding.
- The trainer selects on held-out macro token F1.

**Spatial chain-of-thought.**
- `bev_vqa/utils/nuscenes_gt.py` parses the raw nuScenes tables into ego-frame objects and caches the result.
- `bev_vqa/data/spatial_cot.py` formats and parses the `<scene>…</scene>\nAnswer: …` target.
- `bev_vqa/evaluation/cot_grounding.py` scores generated scenes: object F1 at 2 m / 4 m, position error, count error.

**Evaluation (`bev_vqa/evaluation/`).**
- `nuscenes_qa.py` evaluates every question by default.
  - Exact match after `normalize_answer`; with a CoT model, the answer is the text after the last `Answer:`.
  - Three BEV modes on the same questions: `real`, `shuffle` (a seeded derangement over samples) and `blind` (all-zero map). Grounding gaps are `real` minus each of the others.
  - Published baselines are copied from GridDriver Table IV, with the source cited.
- Training and evaluation build prompts with the same function, `data/dataset.py:build_chat_prompt`.
- `drivelm_nlg.py` computes NLG metrics with `pycocoevalcap` and `nltk`. Arguments are passed by keyword: an older positional call had predictions and references swapped.
- The LLM judge in `llm_judge/` defaults to the same Qwen2.5-3B that is being evaluated. Treat its scores with caution.

**Data loading.** `data/sampler.py` has category-balanced samplers for NuScenes-QA and DriveLM. `training/losses.py:NuScenesBoostLoss` adds status-class reweighting and Gaussian-smoothed count targets.

## Outputs

JSON reports go to `outputs/` and are committed.
- `fullval/`: full-split evaluations.
- `probes/`: BEV feature probes.
- `ablation_*`: legacy runs on 100–500 sampled questions. Most of them predate the bug fixes.

`docs/RICOSTRUZIONE_RICERCA.md` audits the earlier results. `REPORT_COMPLETO_BENCHMARK_E_RISULTATI.md` and `result_new.md` contain claims the audit found unsupported; the density-head ablation they cite was hard-coded and has been removed.
