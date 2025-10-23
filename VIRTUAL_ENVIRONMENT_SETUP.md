# DeepSeek-OCR Virtual Environment Setup

## 🐍 Python Virtual Environment Anweisungen

### Option 1: Conda Environment (Empfohlen)

```bash
# 1. Conda Environment erstellen
conda create -n deepseek-ocr python=3.12.9 -y

# 2. Environment aktivieren
conda activate deepseek-ocr

# 3. Prüfen ob aktiviert
conda info --envs
# Das aktive Environment sollte mit * markiert sein

# 4. Dependencies installieren
pip install -r requirements.txt

# 5. Environment deaktivieren (wenn fertig)
conda deactivate
```

### Option 2: Python venv (Alternative)

```bash
# 1. Virtual Environment erstellen
python -m venv deepseek-ocr-env

# 2. Environment aktivieren
# Windows:
deepseek-ocr-env\Scripts\activate
# Linux/macOS:
source deepseek-ocr-env/bin/activate

# 3. Prüfen ob aktiviert
# Der Prompt sollte (deepseek-ocr-env) zeigen

# 4. Dependencies installieren
pip install -r requirements.txt

# 5. Environment deaktivieren
deactivate
```

### Option 3: Mit dem Setup-Skript (Automatisch)

```bash
# Das Setup-Skript erstellt automatisch ein Conda Environment
python setup.py

# Oder mit den Installationsskripten:
# Windows:
install.bat
# Linux/macOS:
./install.sh
```

## 🔧 Environment-Management

### Environment-Status prüfen
```bash
# Conda
conda list
conda info

# venv
pip list
which python  # Linux/macOS
where python  # Windows
```

### Environment exportieren/importieren
```bash
# Conda Environment exportieren
conda env export > environment.yml

# Conda Environment aus Datei erstellen
conda env create -f environment.yml

# pip Requirements exportieren
pip freeze > requirements.txt

# pip Requirements installieren
pip install -r requirements.txt
```

### Environment löschen
```bash
# Conda Environment löschen
conda env remove -n deepseek-ocr

# venv Environment löschen
# Einfach den Ordner löschen:
rm -rf deepseek-ocr-env  # Linux/macOS
rmdir /s deepseek-ocr-env  # Windows
```

## 🚀 Projekt starten

Nach der Environment-Erstellung:

```bash
# 1. Environment aktivieren
conda activate deepseek-ocr
# oder
source deepseek-ocr-env/bin/activate  # Linux/macOS
deepseek-ocr-env\Scripts\activate     # Windows

# 2. Server starten
python main.py

# 3. Tests ausführen
python -m pytest tests/ -v

# 4. Beispiele ausführen
python examples/api_examples.py
```

## 📝 Environment-spezifische Konfiguration

### .env Datei erstellen
```bash
# Erstelle .env Datei im Projektroot
echo "DEEPSEEK_MODEL_PATH=deepseek-ai/deepseek-ocr" > .env
echo "DEFAULT_RESOLUTION_MODE=base" >> .env
echo "LOG_LEVEL=INFO" >> .env
echo "HOST=0.0.0.0" >> .env
echo "PORT=8000" >> .env
```

### Environment-Variablen setzen
```bash
# Windows (PowerShell)
$env:DEEPSEEK_MODEL_PATH="deepseek-ai/deepseek-ocr"
$env:LOG_LEVEL="DEBUG"

# Linux/macOS
export DEEPSEEK_MODEL_PATH="deepseek-ai/deepseek-ocr"
export LOG_LEVEL="DEBUG"
```

## 🔍 Troubleshooting

### Häufige Probleme

1. **Python-Version nicht korrekt**
```bash
# Prüfe Python-Version
python --version
# Sollte 3.12.9 oder höher sein
```

2. **Environment nicht aktiviert**
```bash
# Prüfe aktives Environment
conda info --envs
# oder
echo $VIRTUAL_ENV  # Linux/macOS
echo %VIRTUAL_ENV%  # Windows
```

3. **Dependencies nicht installiert**
```bash
# Installiere Requirements neu
pip install -r requirements.txt --force-reinstall
```

4. **CUDA-Probleme**
```bash
# Prüfe CUDA-Verfügbarkeit
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

## 📋 Schnellstart-Checkliste

- [ ] Python 3.12.9+ installiert
- [ ] Conda oder venv verfügbar
- [ ] Virtual Environment erstellt
- [ ] Environment aktiviert
- [ ] Dependencies installiert
- [ ] Server startet erfolgreich
- [ ] Tests laufen durch
- [ ] API-Dokumentation erreichbar

## 🎯 Empfohlener Workflow

1. **Conda Environment verwenden** (bessere Dependency-Verwaltung)
2. **Environment immer aktivieren** vor der Arbeit
3. **Requirements.txt verwenden** für reproduzierbare Installationen
4. **Tests ausführen** nach jeder Installation
5. **Logs überwachen** für Debugging

Das Virtual Environment ist essentiell für die Isolation der Projekt-Dependencies und verhindert Konflikte mit anderen Python-Projekten.
