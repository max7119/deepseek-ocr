#!/bin/bash
# DeepSeek-OCR Quick Start Script für Linux/macOS

echo "🚀 DeepSeek-OCR Quick Start"
echo "=========================="

# Prüfe Python-Version
python_version=$(python3 --version 2>&1 | cut -d' ' -f2)
required_version="3.12"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.12+ erforderlich, aktuell: $python_version"
    exit 1
fi

echo "✅ Python $python_version erkannt"

# Prüfe Conda
if ! command -v conda &> /dev/null; then
    echo "❌ Conda nicht gefunden. Bitte installiere Anaconda oder Miniconda."
    exit 1
fi

echo "✅ Conda gefunden"

# Prüfe CUDA
if command -v nvidia-smi &> /dev/null; then
    echo "✅ NVIDIA GPU gefunden"
    CUDA_AVAILABLE=true
else
    echo "⚠️  Keine NVIDIA GPU gefunden. CPU-Modus wird verwendet."
    CUDA_AVAILABLE=false
fi

# Erstelle Conda-Environment
echo "📦 Erstelle Conda-Environment..."
conda create -n deepseek-ocr python=3.12.9 -y

# Aktiviere Environment
echo "🔄 Aktiviere Environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate deepseek-ocr

# Installiere PyTorch
echo "🔥 Installiere PyTorch..."
if [ "$CUDA_AVAILABLE" = true ]; then
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
else
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
fi

# Installiere vLLM
echo "⚡ Installiere vLLM..."
if [ "$CUDA_AVAILABLE" = true ]; then
    pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl
else
    pip install vllm
fi

# Installiere Requirements
echo "📋 Installiere Requirements..."
pip install -r requirements.txt

# Installiere Flash Attention
echo "⚡ Installiere Flash Attention..."
pip install flash-attn==2.7.3 --no-build-isolation || echo "⚠️  Flash Attention Installation fehlgeschlagen (nicht kritisch)"

# Erstelle Verzeichnisse
echo "📁 Erstelle Verzeichnisse..."
mkdir -p logs models data tests examples

# Teste Installation
echo "🧪 Teste Installation..."
python3 -c "
import sys
sys.path.append('.')

try:
    from core.deepseek_processor import DeepSeekOCRProcessor
    from core.preprocessing import ImagePreprocessor
    from utils.number_extraction import NumberExtractor
    print('✅ Alle Module erfolgreich importiert')
except ImportError as e:
    print(f'❌ Import-Fehler: {e}')
    sys.exit(1)

try:
    import torch
    print(f'✅ PyTorch {torch.__version__} verfügbar')
    if torch.cuda.is_available():
        print(f'✅ CUDA verfügbar: {torch.cuda.device_count()} Geräte')
    else:
        print('⚠️  CUDA nicht verfügbar')
except ImportError as e:
    print(f'❌ PyTorch nicht verfügbar: {e}')
    sys.exit(1)

try:
    import fastapi
    print(f'✅ FastAPI {fastapi.__version__} verfügbar')
except ImportError as e:
    print(f'❌ FastAPI nicht verfügbar: {e}')
    sys.exit(1)

print('✅ Installation erfolgreich getestet')
"

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 DeepSeek-OCR erfolgreich installiert!"
    echo ""
    echo "Nächste Schritte:"
    echo "1. Aktiviere das Environment: conda activate deepseek-ocr"
    echo "2. Starte den Server: python main.py"
    echo "3. Öffne die API-Dokumentation: http://localhost:8000/docs"
    echo "4. Führe Tests aus: python -m pytest tests/ -v"
    echo ""
    echo "Für den Start: ./start_server.sh"
else
    echo "❌ Installation fehlgeschlagen!"
    exit 1
fi
