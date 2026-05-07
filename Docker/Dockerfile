FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /workspace

# ------------------------------------------------------------
# System dependencies
# ------------------------------------------------------------
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y \
    git wget curl python3-pip python3.9 python3.9-dev \
    python3.9-venv python3.9-distutils \
    libxi-dev libxmu-dev libxinerama-dev libxcursor-dev libxrandr-dev \
    libgl1-mesa-glx libglib2.0-0 \
    git-lfs tar grep procps vim unzip \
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
# Install Miniconda
# ------------------------------------------------------------
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh && \
    bash /tmp/miniconda.sh -b -p /opt/miniconda && \
    rm /tmp/miniconda.sh
ENV PATH="/opt/miniconda/bin:$PATH"

# ------------------------------------------------------------
# 1. Create Habitat Environment
# ------------------------------------------------------------
RUN \
    # 1. Accept ToS
    /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main && \
    /opt/miniconda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r && \
    conda create -n habitat python=3.9 -y && \
    /bin/bash -c " \
        source activate habitat && \
        \
        # --- Install Habitat-Sim ---
        conda install habitat-sim withbullet headless -c conda-forge -c aihabitat && \
        \
        # --- Install PyTorch (GPU Compute) ---
        conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y && \
        \
        # --- Install habitat-lab ---
        git clone --branch stable https://github.com/facebookresearch/habitat-lab.git /opt/habitat-lab && \
        cd /opt/habitat-lab/habitat-lab && \
        pip install -r requirements.txt && \
        pip install -e . && \
        \
        cd /opt/habitat-lab && \
        pip install -e habitat-baselines/ && \
        pip install jupyterlab && \
        conda clean -a -y \
    "

# ------------------------------------------------------------
# Set Global Git Config for Submodule Clones
# ------------------------------------------------------------
RUN /bin/bash -c " \
    echo '--- Configuring Git for HTTPS ---' && \
    # CRITICAL FIX: Force Git to use HTTPS for submodules (Avoids SSH Key error)
    git config --global url.\"https://github.com/\".insteadOf \"git@github.com:\" \
"

# ------------------------------------------------------------
# 1.5. Install OVON Benchmark 🎯 
# ------------------------------------------------------------
RUN /bin/bash -c " \
    source activate habitat && \
    \
    echo '--- Cloning and Installing OVON ---' && \
    # Cloning will now succeed because the git config is set globally
    git clone --recursive https://github.com/naokiyokoyama/ovon.git /opt/ovon && \
    cd /opt/ovon && \
    \
    # Install the main repository as a package
    pip install -e . && \
    \
    echo '--- Installing Frontier Exploration Dependency ---' && \
    # Install the necessary submodule dependency
    cd frontier_exploration && \
    pip install -e . && \
    cd .. \
"

# ------------------------------------------------------------
# 2. Install DualMap and Dependencies
# ------------------------------------------------------------
RUN /bin/bash -c " \
    source activate habitat && \
    \
    # REMOVED: git config --global ... (It is now done above)
    \
    echo '--- Cloning DualMap ---' && \
    git clone --recurse-submodules https://github.com/Eku127/DualMap.git /opt/DualMap && \
    cd /opt/DualMap && \
    \
    echo '--- Installing Dependencies ---' && \
    apt-get update && apt-get install -y libgl1-mesa-glx && \
    \
    # Install Python Deps
    pip install open3d loguru distinctipy scikit-image open_clip_torch \
                hydra-core omegaconf einops timm supervision ultralytics \
                pympler tabulate faiss-gpu kornia natsort seaborn && \
    \
    echo '--- Installing MobileCLIP ---' && \
    cd 3rdparty/mobileclip && \
    pip install -e . --no-deps && \
    cd ../.. \
"

# ============================================================
# 4. Install Qwen3-VL and LangChain Tooling 
# ============================================================
ENV QWEN_MODEL_DIR = "/workspace/models/Qwen3-VL-30B-A3B-Instruct-AWQ"

RUN /bin/bash -c " \
    source activate habitat && \
    \
    echo '--- Installing Qwen-VL Dependencies ---' && \
    # Install core VLM dependencies, including the necessary quantization tools (auto-gptq)
    pip install --no-cache-dir \
        transformers accelerate optimum torch peft bitsandbytes sentencepiece protobuf \
        auto-gptq autoawq huggingface_hub qwen-vl-utils langchain langchain-core langchain-community && \
    \
    # Install Flash Attention (use --no-build-isolation to fix torch dependency issue)
    pip install flash-attn --no-build-isolation || echo 'Flash Attention failed to build, continuing without it.' \
    \
"
# ============================================================

# ------------------------------------------------------------
# Environment Setup (Drivers & Paths)
# ------------------------------------------------------------
ENV DATA_PATH="/data"
ENV CONDA_DEFAULT_ENV=habitat
ENV PATH="/opt/miniconda/envs/habitat/bin:$PATH"

# --- DUALMAP PATH ---
ENV PYTHONPATH="/opt/DualMap:$PYTHONPATH"

# --- HEADLESS RENDERING FIXES ---
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV NVIDIA_VISIBLE_DEVICES=all
ENV QT_X11_NO_MITSHM=1
ENV DISPLAY=""
ENV EGL_PLATFORM=device
ENV EGL_DEVICE_ID=0
# Force Nvidia EGL Vendor
ENV __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json

# --- CRITICAL: Create the Missing Nvidia Vendor File ---
RUN mkdir -p /usr/share/glvnd/egl_vendor.d/ && \
    echo '{ "file_format_version" : "1.0.0", "ICD" : { "library_path" : "libEGL_nvidia.so.0" } }' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

CMD ["sleep", "infinity"]