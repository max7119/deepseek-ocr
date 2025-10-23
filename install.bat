@echo off
REM DeepSeek-OCR Quick Start Script für Windows

echo 🚀 DeepSeek-OCR Quick Start
echo ==========================

REM Prüfe Python-Version
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python nicht gefunden. Bitte installiere Python 3.12+
    pause
    exit /b 1
)

echo ✅ Python gefunden

REM Prüfe Conda
conda --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Conda nicht gefunden. Bitte installiere Anaconda oder Miniconda.
    pause
    exit /b 1
)

echo ✅ Conda gefunden

REM Prüfe CUDA
nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    echo ✅ NVIDIA GPU gefunden
    set CUDA_AVAILABLE=true
) else (
    echo ⚠️  Keine NVIDIA GPU gefunden. CPU-Modus wird verwendet.
    set CUDA_AVAILABLE=false
)

REM Erstelle Conda-Environment
echo 📦 Erstelle Conda-Environment...
conda create -n deepseek-ocr python=3.12.9 -y

REM Aktiviere Environment
echo 🔄 Aktiviere Environment...
call conda activate deepseek-ocr

REM Installiere PyTorch
echo 🔥 Installiere PyTorch...
if "%CUDA_AVAILABLE%"=="true" (
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
) else (
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
)

REM Installiere vLLM
echo ⚡ Installiere vLLM...
if "%CUDA_AVAILABLE%"=="true" (
    pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl
) else (
    pip install vllm
)

REM Installiere Requirements
echo 📋 Installiere Requirements...
pip install -r requirements.txt

REM Installiere Flash Attention
echo ⚡ Installiere Flash Attention...
pip install flash-attn==2.7.3 --no-build-isolation
if %errorlevel% neq 0 (
    echo ⚠️  Flash Attention Installation fehlgeschlagen (nicht kritisch)
)

REM Erstelle Verzeichnisse
echo 📁 Erstelle Verzeichnisse...
if not exist logs mkdir logs
if not exist models mkdir models
if not exist data mkdir data
if not exist tests mkdir tests
if not exist examples mkdir examples

REM Teste Installation
echo 🧪 Teste Installation...
python -c "import sys; sys.path.append('.'); from core.deepseek_processor import DeepSeekOCRProcessor; from core.preprocessing import ImagePreprocessor; from utils.number_extraction import NumberExtractor; print('✅ Alle Module erfolgreich importiert'); import torch; print(f'✅ PyTorch {torch.__version__} verfügbar'); import fastapi; print(f'✅ FastAPI {fastapi.__version__} verfügbar'); print('✅ Installation erfolgreich getestet')"

if %errorlevel% equ 0 (
    echo.
    echo 🎉 DeepSeek-OCR erfolgreich installiert!
    echo.
    echo Nächste Schritte:
    echo 1. Aktiviere das Environment: conda activate deepseek-ocr
    echo 2. Starte den Server: python main.py
    echo 3. Öffne die API-Dokumentation: http://localhost:8000/docs
    echo 4. Führe Tests aus: python -m pytest tests/ -v
    echo.
    echo Für den Start: start_server.bat
) else (
    echo ❌ Installation fehlgeschlagen!
    pause
    exit /b 1
)

pause
