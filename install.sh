#!/usr/bin/env bash
set -euo pipefail

# One-shot installer for LS Data. Installs:
# - Miniconda (if missing)
# - Conda env with Python 3.11 + GNU Radio and base scientific stack
# - TensorFlow (configurable) and optional PyTorch
# - Project in editable mode (pulls neoradium from GitHub)
#
# Usage:
#   ./install.sh
# Optional env vars:
#   ENV_NAME=lwm               # Conda env name
#   PYTHON_VERSION=3.11        # Python version
#   MINICONDA_DIR=$HOME/miniconda3
#   FORCE_RECREATE=1           # Drop and recreate env if it exists
#   TF_PKG="tensorflow==2.18.0"
#   INSTALL_TORCH=1            # Also install torch/vision/audio (CUDA index below)
#   TORCH_VERSION=2.2.2
#   TORCHVISION_VERSION=0.17.2
#   TORCHAUDIO_VERSION=2.2.2
#   TORCH_INDEX="https://download.pytorch.org/whl/cu121"

ROOT_DIR="$(cd -- "$(dirname "$0")" && pwd)"
ENV_NAME="${ENV_NAME:-lwm}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"
MINICONDA_DIR="${MINICONDA_DIR:-"$HOME/miniconda3"}"
FORCE_RECREATE="${FORCE_RECREATE:-0}"
TF_PKG="${TF_PKG:-tensorflow==2.18.0}"
INSTALL_TORCH="${INSTALL_TORCH:-0}"
TORCH_VERSION="${TORCH_VERSION:-2.2.2}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.17.2}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.2.2}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu121}"
INSTALL_CUDA="${INSTALL_CUDA:-1}"
CUDA_VERSION="${CUDA_VERSION:-12.2}"
CUDNN_PKG="${CUDNN_PKG:-nvidia-cudnn-cu12==9.1.0.70}"

GREEN="$(printf '\033[0;32m')" || true
YELLOW="$(printf '\033[1;33m')" || true
RED="$(printf '\033[0;31m')" || true
BLUE="$(printf '\033[1;34m')" || true
NC="$(printf '\033[0m')" || true

info() { echo -e "${BLUE}[INFO]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
die() { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

install_miniconda() {
    info "Miniconda not found. Installing to ${MINICONDA_DIR}..."
    local installer="/tmp/miniconda.sh"
    curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o "${installer}"
    bash "${installer}" -b -p "${MINICONDA_DIR}"
    rm -f "${installer}"
}

ensure_conda() {
    if command -v conda >/dev/null 2>&1; then
        CONDA_EXE="$(command -v conda)"
    elif [ -x "${MINICONDA_DIR}/bin/conda" ]; then
        CONDA_EXE="${MINICONDA_DIR}/bin/conda"
    else
        install_miniconda
        CONDA_EXE="${MINICONDA_DIR}/bin/conda"
    fi
    CONDA_BASE="$("${CONDA_EXE}" info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
}

configure_channels() {
    info "Configuring conda to use conda-forge with strict priority..."

    local condarc="${HOME}/.condarc"
    if [ -f "${condarc}" ] && [ ! -f "${condarc}.bak" ]; then
        cp "${condarc}" "${condarc}.bak"
        warn "Backed up existing .condarc to ${condarc}.bak"
    fi

    cat > "${condarc}" <<'EOF'
channels:
  - conda-forge
default_channels:
  - https://conda.anaconda.org/conda-forge
channel_priority: strict
EOF

    if ! command -v mamba >/dev/null 2>&1; then
        info "Installing mamba into base environment for faster solves..."
        conda install --override-channels -n base -y -c conda-forge mamba >/dev/null
    else
        info "mamba already present; skipping install"
    fi
}

configure_bashrc() {
    info "Configuring .bashrc to initialize conda automatically..."
    
    local bashrc="${HOME}/.bashrc"
    local conda_init="# Initialize conda
if [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
    source ~/miniconda3/etc/profile.d/conda.sh
elif [ -f \"\${CONDA_BASE}/etc/profile.d/conda.sh\" ]; then
    source \"\${CONDA_BASE}/etc/profile.d/conda.sh\"
fi"
    
    # Check if conda initialization already exists
    if grep -q "Initialize conda" "${bashrc}" 2>/dev/null; then
        info "Conda initialization already present in .bashrc; skipping"
        return
    fi
    
    # Append conda initialization to .bashrc
    echo "" >> "${bashrc}"
    echo "${conda_init}" >> "${bashrc}"
    info "Added conda initialization to .bashrc"
}

add_cuda_path_exports() {
    local bashrc="${HOME}/.bashrc"
    local marker="# LS Data CUDA paths"
    local cuda_home="${MINICONDA_DIR}/envs/${ENV_NAME}"

    if grep -q "${marker}" "${bashrc}" 2>/dev/null; then
        info "CUDA path exports already present in .bashrc; skipping"
        return
    fi

    {
        echo ""
        echo "${marker}"
        echo "export CUDA_HOME=\"${cuda_home}\""
        echo "export LD_LIBRARY_PATH=\"${cuda_home}/lib:\${LD_LIBRARY_PATH}\""
    } >> "${bashrc}"

    info "Added CUDA library path exports to .bashrc"
}

create_env() {
    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        if [ "${FORCE_RECREATE}" = "1" ]; then
            warn "Environment ${ENV_NAME} exists; removing because FORCE_RECREATE=1"
            conda env remove -n "${ENV_NAME}" -y
        else
            warn "Environment ${ENV_NAME} exists; reusing (set FORCE_RECREATE=1 to rebuild)"
        fi
    fi

    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        info "Creating conda environment ${ENV_NAME}..."
        conda create --override-channels -c conda-forge -n "${ENV_NAME}" -y "python=${PYTHON_VERSION}" pip
    fi

    info "Installing base packages and GNU Radio via conda..."
    conda install --override-channels -c conda-forge -n "${ENV_NAME}" -y \
        numpy=1.26.4 scikit-learn=1.4.1 h5py=3.10.0 pandas=2.2.1 tqdm=4.66.2 \
        pkg-config libopenblas gnuradio
}

install_python_stack() {
    info "Activating environment ${ENV_NAME}..."
    # shellcheck disable=SC1091
    conda activate "${ENV_NAME}"

    info "Upgrading pip/setuptools/wheel..."
    pip install --upgrade pip setuptools wheel

    info "Installing TensorFlow (${TF_PKG})..."
    pip install --no-cache-dir "${TF_PKG}"

    if [ "${INSTALL_CUDA}" = "1" ]; then
        info "Installing CUDA toolkit ${CUDA_VERSION} via conda..."
        conda install --override-channels -c nvidia -n "${ENV_NAME}" -y "cuda-toolkit=${CUDA_VERSION}"

        info "Installing cuDNN package (${CUDNN_PKG}) via pip..."
        pip install --no-cache-dir "${CUDNN_PKG}"

        add_cuda_path_exports
    else
        warn "Skipping CUDA/cuDNN installation (set INSTALL_CUDA=1 to enable)"
    fi

    if [ "${INSTALL_TORCH}" = "1" ]; then
        info "Installing PyTorch (${TORCH_VERSION}) with index ${TORCH_INDEX}..."
        pip install --no-cache-dir \
            "torch==${TORCH_VERSION}" \
            "torchvision==${TORCHVISION_VERSION}" \
            "torchaudio==${TORCHAUDIO_VERSION}" \
            --index-url "${TORCH_INDEX}"
    else
        warn "Skipping PyTorch (set INSTALL_TORCH=1 to install)"
    fi

    info "Installing project (editable) and remaining Python dependencies..."
    pip install --no-cache-dir -e "${ROOT_DIR}"
}

main() {
    info "Starting LS Data installation"
    ensure_conda
    configure_channels
    configure_bashrc
    create_env
    install_python_stack
    info "Done. Activate the environment with: conda activate ${ENV_NAME}"
    info "If you need GPU-specific TensorFlow or different PyTorch wheels, adjust TF_PKG/TORCH_INDEX variables."
    info "Note: You may need to run 'source ~/.bashrc' or open a new terminal for conda to be available."
}

main "$@"
