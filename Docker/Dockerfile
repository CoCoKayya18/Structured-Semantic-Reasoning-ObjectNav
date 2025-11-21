# ------------------------------------------------------------
# Habitat "Headless Solver" (v44 - Unified Conda Env)
# (Ubuntu 22.04, CUDA 12.1)
# ------------------------------------------------------------
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# ------------------------------------------------------------
# System dependencies (Python 3.9)
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y \
    git wget curl python3-pip python3.9 python3.9-dev \
    python3.9-venv python3.9-distutils \
    # X11 libs for Conda's Mesa to link against
    libxi-dev libxmu-dev \
    libxinerama-dev \
    libxcursor-dev \
    libxrandr-dev \
    git-lfs \
    tar \
    grep \
    procps \
    && rm -rf /var/lib/apt/lists/* \
    && git lfs install

# ------------------------------------------------------------
# Python base setup (Use python3.9 as the *system* default)
# ------------------------------------------------------------
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.9 1
RUN python3 -m pip install --no-cache-dir --upgrade pip wheel setuptools packaging

# ------------------------------------------------------------
# Set CUDA Arch (RTX 4090)
# ------------------------------------------------------------
ENV TORCH_CUDA_ARCH_LIST=8.9
ENV TCNN_CUDA_ARCHITECTURES=89
ENV CMAKE_CUDA_ARCHITECTURES=89
ENV MAKEFLAGS="-j8"

# ------------------------------------------------------------
# Download VLN-CE dataset into /workspace/data
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y unzip && \
    pip install gdown && \
    mkdir -p /workspace/data && \
    cd /workspace/data && \
    \
    echo "Downloading VLN-CE dataset..." && \
    gdown https://drive.google.com/uc?id=1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm -O R2R_VLNCE_v1-3.zip && \
    gdown https://drive.google.com/uc?id=1fo8F4NKgZDH-bPSdVU3cONAkt5EW-tyr -O R2R_VLNCE_v1-3_preprocessed.zip && \
    \
    echo "Unzipping..." && \
    unzip R2R_VLNCE_v1-3.zip -d ./vlnce_raw && \
    unzip R2R_VLNCE_v1-3_preprocessed.zip -d ./vlnce && \
    \
    echo "Cleaning zip files..." && \
    rm R2R_VLNCE_v1-3.zip && \
    rm R2R_VLNCE_v1-3_preprocessed.zip

# ------------------------------------------------------------
# Install Miniconda
# ------------------------------------------------------------
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/miniconda && \
    rm /tmp/miniconda.sh
# Add conda to PATH for all future RUN, CMD, ENTRYPOINT
ENV PATH="/opt/miniconda/bin:$PATH"

# ------------------------------------------------------------
# Create ONE environment and install EVERYTHING into it
# ------------------------------------------------------------
RUN \
    # 1. Accept ToS
    /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    \
    # 2. Create the env
    conda create -n habitat python=3.9 -y && \
    \
    # 3. Activate the env and install all packages
    /bin/bash -c " \
        source activate habitat && \
        \
        # --- Install Habitat-Sim (CPU Graphics) ---
        conda install habitat-sim withbullet headless -c conda-forge -c aihabitat && \
        \
        # --- Install PyTorch (GPU Compute) ---
        conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y && \
        \
        # --- Install habitat-lab (Python Framework) ---
        git clone --branch stable https://github.com/facebookresearch/habitat-lab.git /opt/habitat-lab && \
        cd /opt/habitat-lab/habitat-lab && \
        pip install -r requirements.txt && \
        pip install -e . && \
        \
        cd /opt/habitat-lab && \
        pip install -e habitat-baselines/ && \
        \
        # --- Install Jupyter (optional) ---
        pip install jupyterlab && \
        \
        # --- Clean up ---
        cd /workspace && \
        conda clean -a -y \
    "

# ------------------------------------------------------------
# Environment variables
# ------------------------------------------------------------
ENV DATA_PATH="/data"
# --- THIS IS THE CRITICAL DRIVER FIX ---
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
# ---
ENV NVIDIA_VISIBLE_DEVICES=all
ENV QT_X11_NO_MITSHM=1
# Set the default env for interactive shells
ENV CONDA_DEFAULT_ENV=habitat
# Add the env's bin to the path
ENV PATH="/opt/miniconda/envs/habitat/bin:$PATH"

# ------------------------------------------------------------
# Default command (Just keep the container alive)
# ------------------------------------------------------------
CMD ["sleep", "infinity"]