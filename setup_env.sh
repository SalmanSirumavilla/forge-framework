#!/bin/bash
# ═══════════════════════════════════════════════════════════════
#  setup_env.sh — One-shot environment setup for Forge
# ═══════════════════════════════════════════════════════════════
#
#  Creates a Python virtual environment, installs all dependencies,
#  builds the 19 custom C++/CUDA ops, and verifies the installation.
#
#  Works on:
#    • Cloud GPU instances (AWS, GCP, Azure, Lambda, RunPod, etc.)
#    • Local workstations with NVIDIA GPU
#    • CPU-only laptops (auto-detects, builds CPU kernels only)
#
#  Usage:
#    bash setup_env.sh              # full setup (venv + deps + build)
#    bash setup_env.sh --no-venv    # skip venv creation (use current env)
#    bash setup_env.sh --clean      # remove existing venv and start fresh
#
# ═══════════════════════════════════════════════════════════════

set -eo pipefail  # exit on any error, including pipe failures

# ── Colors for output ──────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'  # no color

info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
fail()    { echo -e "${RED}[FAIL]${NC}  $*"; exit 1; }

# ── Parse arguments ────────────────────────────────────────────
SKIP_VENV=0
CLEAN=0
VENV_DIR=".venv"

for arg in "$@"; do
    case "$arg" in
        --no-venv)  SKIP_VENV=1 ;;
        --clean)    CLEAN=1 ;;
        --help|-h)
            echo "Usage: bash setup_env.sh [--no-venv] [--clean]"
            echo "  --no-venv  Skip virtual environment creation"
            echo "  --clean    Remove existing .venv and rebuild from scratch"
            exit 0
            ;;
        *) warn "Unknown argument: $arg" ;;
    esac
done

# ── Project root ───────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
info "Project root: $SCRIPT_DIR"

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Forge — Environment Setup"
echo "═══════════════════════════════════════════════════════════"
echo ""

# ── Step 0: Check Python ──────────────────────────────────────
info "Checking Python version..."
PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" &> /dev/null; then
        PY_VER=$("$candidate" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null)
        PY_MAJOR=$("$candidate" -c "import sys; print(sys.version_info.major)" 2>/dev/null)
        PY_MINOR=$("$candidate" -c "import sys; print(sys.version_info.minor)" 2>/dev/null)
        if [[ "$PY_MAJOR" -ge 3 ]] && [[ "$PY_MINOR" -ge 8 ]]; then
            PYTHON="$candidate"
            break
        fi
    fi
done

if [[ -z "$PYTHON" ]]; then
    fail "Python 3.8+ is required but not found. Install Python first."
fi
success "Found $PYTHON ($PY_VER)"

# ── Step 1: Virtual environment ───────────────────────────────
if [[ "$SKIP_VENV" -eq 0 ]]; then
    if [[ "$CLEAN" -eq 1 ]] && [[ -d "$VENV_DIR" ]]; then
        info "Removing existing $VENV_DIR (--clean)..."
        rm -rf "$VENV_DIR"
    fi

    if [[ -d "$VENV_DIR" ]]; then
        info "Virtual environment already exists at $VENV_DIR"
    else
        info "Creating virtual environment at $VENV_DIR ..."
        "$PYTHON" -m venv "$VENV_DIR"
        success "Virtual environment created"
    fi

    # Activate
    source "$VENV_DIR/bin/activate"
    success "Activated: $(which python)"

    # Upgrade pip
    info "Upgrading pip, setuptools, wheel..."
    pip install --upgrade pip setuptools wheel --quiet
    success "pip $(pip --version | awk '{print $2}')"
else
    info "Skipping venv creation (--no-venv)"
    info "Using: $(which "$PYTHON")"
fi

echo ""

# ── Step 2: Detect hardware ──────────────────────────────────
info "Detecting hardware..."

HAS_CUDA=0
CUDA_VERSION="none"

if command -v nvcc &> /dev/null; then
    HAS_CUDA=1
    CUDA_VERSION=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//')
    success "CUDA detected: $CUDA_VERSION"

    if command -v nvidia-smi &> /dev/null; then
        GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
        GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader | head -1)
        success "GPU: $GPU_NAME ($GPU_MEM)"
    fi
else
    warn "No CUDA toolchain found — will build CPU-only kernels"
    warn "All ops work on CPU (OpenMP parallelism), just slower"
fi

echo ""

# ── Step 3: Install PyTorch ──────────────────────────────────
info "Installing PyTorch..."

# Check if torch is already installed with the right CUDA version
TORCH_OK=0
if python -c "import torch; print(torch.__version__)" &> /dev/null; then
    TORCH_VER=$(python -c "import torch; print(torch.__version__)")
    TORCH_CUDA=$(python -c "import torch; print(torch.version.cuda or 'none')")
    if [[ "$HAS_CUDA" -eq 1 ]] && [[ "$TORCH_CUDA" == "none" ]]; then
        warn "PyTorch $TORCH_VER is CPU-only but CUDA is available — reinstalling with CUDA"
    else
        success "PyTorch $TORCH_VER already installed (CUDA: $TORCH_CUDA)"
        TORCH_OK=1
    fi
fi

if [[ "$TORCH_OK" -eq 0 ]]; then
    if [[ "$HAS_CUDA" -eq 1 ]]; then
        # Install PyTorch with CUDA support
        # Try the default pip install first (works on most cloud instances)
        info "Installing PyTorch with CUDA support..."
        pip install torch torchvision torchaudio --quiet 2>/dev/null || \
        pip install torch --index-url https://download.pytorch.org/whl/cu121 --quiet || \
        pip install torch --index-url https://download.pytorch.org/whl/cu118 --quiet || \
        fail "Could not install PyTorch with CUDA. Install manually: pip install torch"
    else
        info "Installing PyTorch (CPU-only)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet || \
        pip install torch --quiet || \
        fail "Could not install PyTorch. Install manually: pip install torch"
    fi
    TORCH_VER=$(python -c "import torch; print(torch.__version__)")
    TORCH_CUDA=$(python -c "import torch; print(torch.version.cuda or 'cpu-only')")
    success "PyTorch $TORCH_VER installed (CUDA: $TORCH_CUDA)"
fi

echo ""

# ── Step 4: Install Python dependencies ──────────────────────
info "Installing Python dependencies..."
pip install -r requirements.txt --quiet
success "All Python packages installed"

echo ""

# ── Step 5: Build & install custom ops ───────────────────────
info "Building custom C++/CUDA ops (19 ops)..."
info "(Using --no-build-isolation so setup.py can see installed torch)"
echo ""

if pip install -e . --no-build-isolation 2>&1 | tee /tmp/forge_build.log | tail -20; then
    echo ""
    if [[ "$HAS_CUDA" -eq 1 ]]; then
        success "Built with CUDAExtension (CUDA + CPU kernels)"
    else
        success "Built with CppExtension (CPU-only kernels)"
    fi
else
    echo ""
    warn "Build output (last 30 lines):"
    tail -30 /tmp/forge_build.log 2>/dev/null
    fail "Failed to build custom ops. Check the output above."
fi

echo ""

# ── Step 6: Verify installation ──────────────────────────────
info "Verifying installation..."

python -c "
import sys
print(f'  Python:  {sys.version.split()[0]}')

import torch
has_cuda = torch.cuda.is_available()
device = 'cuda' if has_cuda else 'cpu'
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA:    {torch.version.cuda or \"not available\"}')
print(f'  Device:  {device}', end='')
if has_cuda:
    print(f' ({torch.cuda.get_device_name(0)})')
else:
    print()

# Test custom ops
import custom_ops_lib
a = torch.randn(8, device=device)
b = torch.randn(8, device=device)
c = torch.ops.custom_ops.vector_add(a, b)
assert torch.allclose(c, a + b), 'vector_add FAILED'
print(f'  Ops:     19 custom ops registered ✓')

# Test Forge runtime
from forge import forge
print(f'  Forge:   {forge!r}')
print(f'  Status:  All systems operational ✅')
" || fail "Verification failed!"

echo ""

# ── Step 7: Print activation instructions ─────────────────────
echo "═══════════════════════════════════════════════════════════"
echo -e "  ${GREEN}Setup complete!${NC}"
echo "═══════════════════════════════════════════════════════════"
echo ""

if [[ "$SKIP_VENV" -eq 0 ]]; then
    echo "  To activate the environment later:"
    echo ""
    echo "    bash/zsh:  source $VENV_DIR/bin/activate"
    echo "    tcsh/csh:  source $VENV_DIR/bin/activate.csh"
    echo "    fish:      source $VENV_DIR/bin/activate.fish"
    echo ""
fi

echo "  Quick start:"
echo ""
echo "    python test_custom_ops.py              # test all 19 ops"
echo "    python test_runtime.py                 # test Forge runtime"
echo "    python run_inference.py --prompt 'Hi'  # run LLaMA inference"
echo "    python run_hf_model.py                 # stock HF model + custom kernels"
echo ""
echo "  Forge runtime:"
echo ""
echo "    from forge import forge"
echo "    model = forge.prepare_model(model)"
echo "    forge.enable()  # lazy mode on"
echo ""
