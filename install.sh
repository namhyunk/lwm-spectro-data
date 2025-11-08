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
echo -e "\n${YELLOW}[4/5] Installing system dependencies...${NC}"
apt-get update -qq
apt-get install -y pkg-config libopenblas-dev
echo -e "${GREEN}✓ System dependencies installed${NC}"

# Step 5: Install the package in development mode
echo -e "\n${YELLOW}[5/5] Installing LS Data package...${NC}"
cd "$INSTALL_DIR/ls_data"

# Install Python 3.11 and scientific dependencies with conda first (faster and more reliable)
echo "Installing Python 3.11 and scientific packages with conda..."
conda install -y --override-channels -c conda-forge python=3.11 numpy scipy matplotlib scikit-learn h5py pandas seaborn pyyaml tqdm

# Install GNU Radio (required for signal generation)
echo "Installing GNU Radio..."
conda install -y --override-channels -c conda-forge gnuradio

# Install the package in editable mode
echo "Installing ls-data in development mode..."
pip install -e .

echo -e "\n${GREEN}=========================================="
echo "✓ Installation completed successfully!"
echo "==========================================${NC}"
echo ""
echo "To activate conda in your current shell, run:"
echo "  source ~/.bashrc"
echo ""
echo "Or start a new terminal session."
echo ""
echo "To verify installation, run:"
echo "  python -c 'import ls_data; print(ls_data.__file__)'"
echo ""

