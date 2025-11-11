#!/bin/bash
set -e  # Exit on error

echo "=========================================="
echo "LS Data Installation Script"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Installation directory
INSTALL_DIR="/workspace"
MINICONDA_DIR="${INSTALL_DIR}/miniconda3"

# Step 1: Check if Miniconda is already installed
echo -e "\n${YELLOW}[1/5] Checking Miniconda installation...${NC}"
if [ -d "$MINICONDA_DIR" ]; then
    echo -e "${GREEN}✓ Miniconda already installed at $MINICONDA_DIR${NC}"
else
    echo "Installing Miniconda..."
    cd "$INSTALL_DIR"
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash Miniconda3-latest-Linux-x86_64.sh -b -p "$MINICONDA_DIR"
    rm Miniconda3-latest-Linux-x86_64.sh
    echo -e "${GREEN}✓ Miniconda installed${NC}"
fi

# Initialize conda
export PATH="${MINICONDA_DIR}/bin:$PATH"
source "${MINICONDA_DIR}/etc/profile.d/conda.sh"

# Initialize conda for bash if not already done
if ! grep -q "conda initialize" ~/.bashrc; then
    "${MINICONDA_DIR}/bin/conda" init bash
    echo -e "${GREEN}✓ Conda initialized in .bashrc${NC}"
fi

# Step 2: Configure conda channels
echo -e "\n${YELLOW}[2/5] Configuring conda channels...${NC}"
conda config --remove channels defaults 2>/dev/null || true
conda config --add channels conda-forge
conda config --set channel_priority strict
# Ensure only conda-forge is used
conda config --show channels
echo -e "${GREEN}✓ Configured to use conda-forge${NC}"

# Step 3: Install Mamba (optional but recommended for speed)
echo -e "\n${YELLOW}[3/5] Checking Mamba installation...${NC}"
if command -v mamba &> /dev/null; then
    echo -e "${GREEN}✓ Mamba already installed${NC}"
else
    echo "Installing Mamba..."
    conda install -n base mamba -y --override-channels -c conda-forge
    echo -e "${GREEN}✓ Mamba installed${NC}"
fi

# Step 4: Install system dependencies
echo -e "\n${YELLOW}[4/7] Installing system dependencies...${NC}"
apt-get update -qq
apt-get install -y pkg-config libopenblas-dev
echo -e "${GREEN}✓ System dependencies installed${NC}"

# Step 5: Create conda environment
echo -e "\n${YELLOW}[5/7] Creating conda environment 'lwm'...${NC}"
ENV_NAME="lwm"

# Check if environment already exists
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${YELLOW}Environment '${ENV_NAME}' already exists. Removing it...${NC}"
    conda env remove -n "${ENV_NAME}" -y
fi

# Create new environment with Python 3.11
echo "Creating new environment with Python 3.11..."
conda create -n "${ENV_NAME}" python=3.11 -y --override-channels -c conda-forge
echo -e "${GREEN}✓ Environment '${ENV_NAME}' created${NC}"

# Step 6: Install base scientific packages in lwm environment
# Note: scipy and matplotlib versions are managed by pip (see pyproject.toml)
# to ensure compatibility with Sionna 1.2.1 (requires scipy>=1.14.1, matplotlib>=3.10)
echo -e "\n${YELLOW}[6/8] Installing base scientific packages in '${ENV_NAME}' environment...${NC}"
conda install -n "${ENV_NAME}" -y --override-channels -c conda-forge \
    numpy=1.26.4 scikit-learn=1.4.1 h5py=3.10.0 pandas=2.2.1 tqdm=4.66.2
echo -e "${GREEN}✓ Base scientific packages installed${NC}"
echo -e "${YELLOW}Note: scipy, matplotlib, seaborn, pyyaml will be installed via pip for version compatibility${NC}"

# Step 7: Install GNU Radio (required for signal generation)
echo -e "\n${YELLOW}[7/11] Installing GNU Radio in '${ENV_NAME}' environment...${NC}"
conda install -n "${ENV_NAME}" -y --override-channels -c conda-forge gnuradio
echo -e "${GREEN}✓ GNU Radio installed${NC}"

# Step 8: Install Jupyter and IPython kernel
echo -e "\n${YELLOW}[8/11] Installing Jupyter and IPython kernel...${NC}"
conda install -n "${ENV_NAME}" -y --override-channels -c conda-forge ipykernel jupyter
echo -e "${GREEN}✓ Jupyter and IPython kernel installed${NC}"

# Step 9: Register kernel with Jupyter
echo -e "\n${YELLOW}[9/11] Registering kernel with Jupyter...${NC}"
source "${MINICONDA_DIR}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"
python -m ipykernel install --user --name "${ENV_NAME}" --display-name "Python (${ENV_NAME})"
echo -e "${GREEN}✓ Kernel registered as 'Python (${ENV_NAME})'${NC}"

# Step 10: Install PyTorch with CUDA support
echo -e "\n${YELLOW}[10/11] Installing PyTorch 2.8.0 with CUDA 12.8...${NC}"
pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
    --index-url https://download.pytorch.org/whl/cu128
echo -e "${GREEN}✓ PyTorch 2.8.0 with CUDA 12.8 installed${NC}"

# Step 11: Install TensorFlow
echo -e "\n${YELLOW}[11/11] Installing TensorFlow 2.18.0...${NC}"
pip install --no-cache-dir tensorflow==2.18.0
echo -e "${GREEN}✓ TensorFlow 2.18.0 installed${NC}"

# Step 12: Install the package in development mode
echo -e "\n${YELLOW}[12/12] Installing LS Data package and dependencies...${NC}"
cd "$INSTALL_DIR/ls_data"

# Install the package in editable mode with all dependencies
echo "Installing ls-data in development mode with all dependencies..."
pip install -e .

echo -e "\n${GREEN}=========================================="
echo "✓ Installation completed successfully!"
echo "==========================================${NC}"
echo ""
echo "To use the installed package, activate the conda environment:"
echo -e "  ${YELLOW}conda activate ${ENV_NAME}${NC}"
echo ""
echo "To activate conda in your current shell (if not already done):"
echo "  source ~/.bashrc"
echo ""
echo "To verify installation, run:"
echo "  conda activate ${ENV_NAME}"
echo "  python -c 'import ls_data; print(ls_data.__file__)'"
echo ""

