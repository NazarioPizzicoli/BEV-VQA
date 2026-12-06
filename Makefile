# ==============================================================================
# Makefile for BEV-VLM on RobeSafe GPU Server (RTX PRO 5000 Blackwell)
# Based on the official RobeSafe Research Group GPU Server Usage Guide
# ==============================================================================

USER_NAME      := $(shell whoami)
TAG_NAME       := v1
IMAGE_NAME     := bev_vlm
WANDB_API_KEY  := $(shell echo $$WANDB_API_KEY)
HF_TOKEN       := $(shell echo $$HF_TOKEN)
UID            := $(shell id -u)
GID            := $(shell id -g)
DATA_PATH      ?= /mnt/data/$(USER_NAME)
# Checkpoints live on the fast internal disk too (not in /home); sync them to the NFS when done.
CKPT_PATH      ?= /mnt/data/$(USER_NAME)/checkpoints
# HuggingFace models (Qwen 3B ~6 GB, 7B ~15 GB): /mnt/data, not / (guideline: no large data on / or /home).
HF_CACHE       ?= /mnt/data/$(USER_NAME)/hf_cache
GPU_ID         ?= 0

CONTAINER_SUFFIX ?=
CONTAINER_NAME   ?= $(IMAGE_NAME)_$(USER_NAME)$(CONTAINER_SUFFIX)

# Docker run definition adhering strictly to RobeSafe guidelines:
# - runtime=nvidia
# - gpus device=$(GPU_ID)
# - ipc host (for PyTorch DataLoader multi-worker memory sharing)
# - net host (host networking)
# - NCCL_P2P_DISABLE=1 (mandatory for multi-GPU training on RobeSafe Proxmox)
# - User UID/GID mapped execution (prevents root-owned files on host)
define run_docker
	docker run -it --rm \
		--net host \
		--gpus device=$(strip $(if $(3),$(3),$(GPU_ID))) \
		--ipc host \
		--runtime=nvidia \
		--name=$(strip $(IMAGE_NAME)_$(USER_NAME)$(if $(2),$(strip $(2)),$(CONTAINER_SUFFIX))) \
		-u $(USER_NAME) \
		-v $(CURDIR):/home/$(USER_NAME)/workspace \
		-v $(DATA_PATH):/home/$(USER_NAME)/data \
		-v $(CKPT_PATH):/home/$(USER_NAME)/workspace/checkpoints \
		-v $(HF_CACHE):/home/$(USER_NAME)/.cache/huggingface \
		-e WANDB_API_KEY=$(WANDB_API_KEY) \
		-e HF_TOKEN=$(HF_TOKEN) \
		-e NCCL_P2P_DISABLE=1 \
		-e BEV_VQA_BEV_DIR=/home/$(USER_NAME)/data/dataset/bev_features \
		-e BEV_VQA_DATASETS_DIR=/home/$(USER_NAME)/data/vqa_datasets/unified \
		-e PYTHONPATH=/home/$(USER_NAME)/workspace \
		'$(IMAGE_NAME)':$(TAG_NAME) \
		$(1)
endef

.PHONY: help build run attach verify train eval eval-dlm judge-dlm eval-drivelm eval-nuscenes interactive demo train-dryrun train-nuscenes-64 train-drivelm-64 test

help:
	@echo "RobeSafe BEV-VLM Management Commands:"
	@echo "  make build               Build Docker image with UID/GID matching"
	@echo "  make verify [GPU_ID=0]   Run hardware and PyTorch forward pass verification"
	@echo "  make interactive         Launch full interactive REPL demo with banner"
	@echo "  make demo                Run single-shot random visual demo with banner"
	@echo "  make run [GPU_ID=0]      Launch interactive bash shell inside container with banner"
	@echo "  make attach              Attach to a running detached container"
	@echo "  make eval-drivelm        Run DriveLM evaluation pipeline"
	@echo "  make eval-nuscenes       Run NuScenes-QA evaluation pipeline"
	@echo "  make train-dryrun        Test 2 training steps at 64 tokens (sanity check)"
	@echo "  make train-nuscenes-64   Train BEV-VLM on NuScenes-QA scaled to 64 tokens (8x8)"
	@echo "  make train-drivelm-64    Train BEV-VLM on DriveLM scaled to 64 tokens (8x8)"
	@echo "  make test                Run pytest test suite"
	@echo "  make train RUN=name ARGS='...'  scripts/train.py -> checkpoints/RUN (container bev_vlm_USER_RUN)"
	@echo "  make eval  RUN=name [ARGS='...'] full NuScenes-QA val of checkpoints/RUN/best_model -> outputs/fullval/RUN.json"

build:
	docker build . -t '$(IMAGE_NAME)':$(TAG_NAME) --force-rm \
		--build-arg USER=$(USER_NAME) \
		--build-arg USER_ID=$(UID) \
		--build-arg USER_GID=$(GID)

attach:
	docker exec -it $(IMAGE_NAME)_$(shell whoami) bash

run:
	$(call run_docker, "python scripts/banner.py && exec bash")

interactive:
	$(call run_docker, "python scripts/banner.py && python scripts/inference_interactive.py --interactive --terminal-viz", _interactive)

interactive-64:
	$(call run_docker, "python scripts/banner.py && python scripts/inference_interactive.py --interactive --terminal-viz --checkpoint checkpoints/sota_nuscenes_64tokens/best_model --spatial-shape 8 8 --num-tokens 64", _interactive)

demo:
	$(call run_docker, "python scripts/banner.py && python scripts/inference_interactive.py --random --terminal-viz", _demo)

verify:
	$(call run_docker, "python scripts/verify_docker_environment.py")

eval-drivelm:
	$(call run_docker, "python scripts/evaluate_drivelm_nlg.py --checkpoint checkpoints/ablation_pos_embed/2d_polar_metric/drivelm/best_model --num-samples 100")

eval-drivelm-64:
	$(call run_docker, "python scripts/evaluate_drivelm_nlg.py --checkpoint checkpoints/sota_drivelm_64tokens/best_model --num-samples 200 --report-path outputs/drivelm_64tokens_eval_report.json")

eval-nuscenes:
	$(call run_docker, "python scripts/evaluate_nuscenes_qa.py --checkpoint checkpoints/ablation_pos_embed/2d_polar_metric/nuscenes_qa/best_model --report-path outputs/nuscenes_qa_32tokens_fullval_report.json")

eval-nuscenes-64:
	$(call run_docker, "bash scripts/eval_64.sh")

train-dryrun:
	$(call run_docker, "python scripts/train_sota_nuscenes_boost.py --arch-type multiscale_peak --pos-embed-type 2d_polar_metric --spatial-shape 8 8 --num-tokens 64 --batch-size 4 --grad-accum 4 --dry-run")

train-nuscenes-64:
	$(call run_docker, "python scripts/train_sota_nuscenes_boost.py --arch-type multiscale_peak --pos-embed-type 2d_polar_metric --spatial-shape 8 8 --num-tokens 64 --batch-size 4 --grad-accum 4 --output-dir checkpoints/sota_nuscenes_64tokens --report-path outputs/sota_nuscenes_64tokens_report.json")

train-drivelm-64:
	$(call run_docker, "bash scripts/train_drivelm_64.sh")

test:
	$(call run_docker, "pytest tests/ -v")

# Unified trainer. Example (inside tmux):
#   make train GPU_ID=0 RUN=grid8_none_s42 ARGS="--grid 8 --cot none --seed 42"
# After an interruption, the same command with ARGS="... --resume" continues the run.
RUN  ?= dev
ARGS ?=
train:
	$(call run_docker, "python scripts/train.py --output-dir checkpoints/$(RUN) $(ARGS) 2>&1 | tee -a checkpoints/$(RUN).log", _$(RUN))

eval:
	$(call run_docker, "mkdir -p outputs/fullval && python scripts/evaluate_nuscenes_qa.py --checkpoint checkpoints/$(RUN)/best_model --report-path outputs/fullval/$(RUN).json $(ARGS) 2>&1 | tee outputs/fullval/$(RUN).log", _eval_$(RUN))

# DriveLM (ego-frame tags): generation in real/shuffle/blind, then the open LLM judge on the predictions.
JUDGE ?= Qwen/Qwen2.5-14B-Instruct
eval-dlm:
	$(call run_docker, "mkdir -p outputs/drivelm && python scripts/evaluate_drivelm.py --checkpoint checkpoints/$(RUN)/best_model --report-path outputs/drivelm/$(RUN).json $(ARGS) 2>&1 | tee outputs/drivelm/$(RUN).log", _evaldlm_$(RUN))

judge-dlm:
	$(call run_docker, "python scripts/judge_drivelm.py --report-path outputs/drivelm/$(RUN).json --judge-model $(JUDGE) $(ARGS) 2>&1 | tee outputs/drivelm/$(RUN).judge.log", _judge_$(RUN))
