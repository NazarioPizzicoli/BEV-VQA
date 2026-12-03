# ==============================================================================
# Dockerfile for BEV-VLM on RobeSafe HPC (NVIDIA RTX PRO 5000 / Blackwell)
# Fully aligned with RobeSafe Research Group GPU Server Guidelines
# ==============================================================================

FROM nvidia/cuda:12.9.1-devel-ubuntu24.04 AS base

# Environment variables
ENV FORCE_CUDA="1" \
    TZ=Europe/Madrid \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

# Set timezone
RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# Obtain the UID and GID of the current user to prevent file permission mismatches
ARG USER=nazario.pizzicoli
ARG USER_ID=10009
ARG USER_GID=10002

# Remove default 'ubuntu' user present in Ubuntu 24.04 base image
RUN userdel -r ubuntu 2>/dev/null || true

# Create group and user matching the host UID/GID
RUN (groupadd -g $USER_GID robesafe 2>/dev/null || groupadd -g $USER_GID $USER 2>/dev/null || true) \
    && (useradd --uid $USER_ID --gid $USER_GID -m -s /bin/bash $USER 2>/dev/null || useradd -m -s /bin/bash $USER) \
    && apt-get update && apt-get install -y sudo \
    && echo "$USER ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/$USER \
    && chmod 0440 /etc/sudoers.d/$USER

# Install system dependencies (build tools, OpenGL/OpenCV support, Python runtime)
RUN apt-get update && apt-get install -y --no-install-recommends \
    mesa-utils \
    libglapi-mesa \
    libgl1 \
    libglx-mesa0 \
    libglib2.0-0 \
    build-essential \
    cmake \
    git \
    curl \
    ca-certificates \
    python3-dev \
    python-is-python3 \
    python3-pip \
    python3-setuptools \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install uv for high-speed, deterministic Python package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Switch to the non-root user matching the host
USER $USER
ENV HOME="/home/$USER"
ENV PATH="/home/$USER/.local/bin:$PATH"
WORKDIR /home/$USER/workspace

# Create virtual environment with Python 3.12
RUN uv venv /home/$USER/.venv --python 3.12
ENV VIRTUAL_ENV="/home/$USER/.venv"
ENV PATH="/home/$USER/.venv/bin:$PATH"

# Install PyTorch with CUDA 12.8+ wheel (natively includes sm_120 kernels for RTX PRO 5000 Blackwell)
RUN uv pip install --no-cache torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Pre-install project requirements from PyPI (torch is already satisfied)
COPY --chown=$USER:$USER pyproject.toml /home/$USER/workspace/pyproject.toml
RUN uv pip install --no-cache -e ".[dev]"

# Pre-download required NLTK resources for offline DriveLM evaluation
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('wordnet'); nltk.download('omw-1.4')"

# Copy codebase
COPY --chown=$USER:$USER . /home/$USER/workspace

# Register package in editable mode
RUN uv pip install --no-cache --no-deps -e .

ENTRYPOINT [ "/bin/bash", "-l", "-c" ]
CMD [ "bash" ]
