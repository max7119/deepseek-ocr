# DeepSeek-OCR Virtual Environment Setup für Ihr System

## 🐍 Anweisungen für Python 3.11.9 ohne Conda

Da Conda nicht verfügbar ist, verwenden wir Python venv:

### Schritt 1: Virtual Environment erstellen

```powershell
# Im Projektverzeichnis (deepseek-ocr)
python -m venv deepseek-ocr-env
```

### Schritt 2: Environment aktivieren

```powershell
# Windows PowerShell
deepseek-ocr-env\Scripts\Activate.ps1

# Falls PowerShell Execution Policy Probleme:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
deepseek-ocr-env\Scripts\Activate.ps1

# Alternative mit cmd:
deepseek-ocr-env\Scripts\activate.bat
```

### Schritt 3: Prüfen ob aktiviert

```powershell
# Der Prompt sollte (deepseek-ocr-env) zeigen
python --version
pip --version
```

### Schritt 4: Dependencies installieren

```powershell
# Upgrade pip zuerst
python -m pip install --upgrade pip

# Installiere Requirements
pip install -r requirements.txt
```

### Schritt 5: Server testen

```powershell
# Teste ob alles funktioniert
python -c "import fastapi; print('FastAPI installiert')"
python -c "import torch; print(f'PyTorch {torch.__version__} installiert')"

# Starte Server
python main.py
```

## 🔧 Alternative: Mit dem Setup-Skript

Da Sie Python 3.11.9 haben (anstatt 3.12.9), müssen wir die requirements.txt anpassen:

```powershell
# Erstelle angepasste requirements.txt für Python 3.11
python -m venv deepseek-ocr-env
deepseek-ocr-env\Scripts\Activate.ps1

# Installiere kompatible Versionen
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install fastapi==0.104.1
pip install uvicorn[standard]==0.24.0
pip install opencv-python==4.8.1.78
pip install Pillow==10.1.0
pip install numpy==1.24.3
pip install pydantic==2.5.0
pip install transformers>=4.40.0
pip install vllm==0.8.5
pip install flash-attn==2.7.3 --no-build-isolation
```

## 🚀 Schnellstart für Ihr System

```powershell
# 1. Virtual Environment erstellen
python -m venv deepseek-ocr-env

# 2. Aktivieren
deepseek-ocr-env\Scripts\Activate.ps1

# 3. Dependencies installieren
pip install --upgrade pip
pip install fastapi uvicorn opencv-python pillow numpy pydantic

# 4. Server starten
python main.py
```

## 📝 Environment-Management

### Aktivieren/Deaktivieren
```powershell
# Aktivieren
deepseek-ocr-env\Scripts\Activate.ps1

# Deaktivieren
deactivate

# Prüfen ob aktiv
echo $env:VIRTUAL_ENV
```

### Environment löschen
```powershell
# Deaktivieren zuerst
deactivate

# Ordner löschen
Remove-Item -Recurse -Force deepseek-ocr-env
```

## 🔍 Troubleshooting für Ihr System

### PowerShell Execution Policy
```powershell
# Falls Activation-Skript nicht läuft:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Python-Version Kompatibilität
```powershell
# Prüfe Python-Version
python --version
# 3.11.9 ist kompatibel, aber wir müssen PyTorch-Versionen anpassen
```

### CUDA-Prüfung
```powershell
# Prüfe ob NVIDIA GPU verfügbar
nvidia-smi
```

## 📋 Ihr spezifischer Setup-Workflow

1. **Virtual Environment erstellen:**
   ```powershell
   python -m venv deepseek-ocr-env
   ```

2. **Environment aktivieren:**
   ```powershell
   deepseek-ocr-env\Scripts\Activate.ps1
   ```

3. **Grundlegende Dependencies installieren:**
   ```powershell
   pip install --upgrade pip
   pip install fastapi uvicorn opencv-python pillow numpy pydantic
   ```

4. **Server testen:**
   ```powershell
   python main.py
   ```

5. **API testen:**
   - Öffne Browser: http://localhost:8000/docs

## 🎯 Empfehlung für Ihr System

Da Sie Python 3.11.9 haben, empfehle ich:

1. **Verwende Python venv** (nicht Conda)
2. **Installiere PyTorch 2.1.0** (kompatibel mit Python 3.11)
3. **Teste schrittweise** die Installation
4. **Verwende CPU-Modus** falls CUDA-Probleme auftreten

Das Virtual Environment ist jetzt bereit für Ihr DeepSeek-OCR-Projekt!
