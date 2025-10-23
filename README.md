# DeepSeek-OCR API

Eine hochmoderne FastAPI-basierte OCR-Lösung, die die neue DeepSeek-OCR-Technologie nutzt, um 8-stellige Nummern mit höchster Genauigkeit aus Bildern zu extrahieren.

## 🚀 Features

- **Multi-Resolution Ensemble**: Verarbeitung mit verschiedenen Auflösungsmodi (tiny, small, base, large, gundam)
- **Grounding-basierte Lokalisierung**: Räumliche Referenzierung erkannten Textes mit Bounding Boxes
- **Umfassende Bildvorverarbeitung**: OpenCV + PIL-basierte Preprocessing-Pipeline
- **ROI-Extraktion**: Fokussierte Verarbeitung interessanter Regionen
- **Konsens-Berechnung**: Voting-Mechanismus für maximale Genauigkeit
- **vLLM-optimierte Inference**: Bis zu 2500 tokens/sec auf A100-40G
- **Asynchrone Verarbeitung**: Parallele Batch-Processing für hohen Durchsatz

## 🏗️ Architektur

### Technologie-Stack
- **OCR-Engine**: DeepSeek-OCR (3B VLM-Modell mit LLM-zentriertem Vision Encoder)
- **Framework**: FastAPI für REST-API
- **Deep Learning**: PyTorch 2.6.0, vLLM 0.8.5, Transformers
- **CUDA**: 11.8 oder 12.4
- **Python**: 3.12.9

### API-Endpoints
- `POST /api/v1/ocr` - Ensemble-Verarbeitung mit maximaler Genauigkeit
- `POST /api/v1/ocr-fast` - Optimierte Schnellverarbeitung
- `GET /api/v1/health` - Service-Statusüberwachung
- `GET /api/v1/metrics` - Detaillierte Performance-Metriken

## 📦 Installation

### Voraussetzungen
- Python 3.12.9
- CUDA 11.8 oder 12.4
- Mindestens 8GB GPU-Speicher (empfohlen: 16GB+)
- Linux/Windows mit CUDA-Unterstützung

### Schritt 1: Repository klonen
```bash
git clone https://github.com/deepseek-ai/DeepSeek-OCR.git
cd deepseek-ocr
```

### Schritt 2: Conda-Environment erstellen
```bash
conda create -n deepseek-ocr python=3.12.9 -y
conda activate deepseek-ocr
```

### Schritt 3: PyTorch installieren
```bash
# Für CUDA 11.8
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118

# Für CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### Schritt 4: vLLM installieren
```bash
# Für CUDA 11.8
pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl

# Für CUDA 12.4
pip install vllm-0.8.5+cu124-cp38-abi3-manylinux1_x86_64.whl
```

### Schritt 5: Weitere Dependencies installieren
```bash
pip install -r requirements.txt
pip install flash-attn==2.7.3 --no-build-isolation
```

### Schritt 6: Server starten
```bash
python main.py
```

Der Server läuft dann auf `http://localhost:8000`

## 🔧 Konfiguration

### Environment-Variablen
```bash
# Model-Konfiguration
export DEEPSEEK_MODEL_PATH="deepseek-ai/deepseek-ocr"
export DEFAULT_RESOLUTION_MODE="base"

# Server-Konfiguration
export HOST="0.0.0.0"
export PORT=8000
export WORKERS=1

# Logging
export LOG_LEVEL="INFO"
export LOG_FILE="deepseek_ocr.log"
```

### Resolution-Modi
- **tiny** (512x512): 64 tokens - Für kleine Bilder
- **small** (640x640): 100 tokens - Für mittlere Bilder
- **base** (768x768): 256 tokens - Standard-Balance
- **large** (1024x1024): 400 tokens - Für große Bilder
- **gundam** (1280x1280): Dynamic tokens - Für ultra-hochauflösende Dokumente

## 📖 API-Dokumentation

### Ensemble-Verarbeitung (`POST /api/v1/ocr`)

Maximale Genauigkeit durch Multi-Resolution und Multi-Preprocessing Ensemble.

**Request:**
```json
{
  "image_data": "base64_encoded_image",
  "resolution_mode": "base",
  "ensemble_mode": true
}
```

**Response:**
```json
{
  "numbers": ["12345678-9"],
  "confidence_scores": {"12345678-9": 100.0},
  "consensus_strength": 85.5,
  "raw_text": "Document number: 12345678-9",
  "total_variants_processed": 15,
  "resolution_modes_used": ["tiny", "small", "base", "large"],
  "grounding_boxes": [
    {
      "number": "12345678-9",
      "bbox": [100, 200, 150, 30],
      "confidence": 95.0
    }
  ],
  "processing_time_ms": 2500.5,
  "model_info": {
    "model_path": "deepseek-ai/deepseek-ocr",
    "ensemble_mode": true
  }
}
```

### Schnellverarbeitung (`POST /api/v1/ocr-fast`)

Optimierte Single-Pass-Verarbeitung für niedrige Latenz.

**Request:**
```json
{
  "image_data": "base64_encoded_image",
  "resolution_mode": "base",
  "ensemble_mode": false
}
```

**Response:**
```json
{
  "numbers": ["12345678-9"],
  "confidence_scores": {"12345678-9": 85.0},
  "consensus_strength": 85.0,
  "raw_text": "Document number: 12345678-9",
  "total_variants_processed": 1,
  "resolution_modes_used": ["base"],
  "grounding_boxes": [],
  "processing_time_ms": 800.2,
  "model_info": {
    "model_path": "deepseek-ai/deepseek-ocr",
    "ensemble_mode": false
  }
}
```

### Health Check (`GET /api/v1/health`)

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": true,
  "memory_usage": {
    "total": "32.0GB",
    "available": "16.5GB",
    "used": "15.5GB",
    "percent": "48.4%"
  },
  "uptime_seconds": 3600.5
}
```

## 🧪 Testing

### Unit Tests
```bash
pytest tests/ -v
```

### Integration Tests
```bash
pytest tests/integration/ -v
```

### Performance Tests
```bash
pytest tests/performance/ -v
```

### Beispiel-Test
```python
import requests
import base64

# Test-Bild laden und kodieren
with open("test_image.png", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

# OCR-Anfrage senden
response = requests.post(
    "http://localhost:8000/api/v1/ocr",
    json={
        "image_data": image_data,
        "resolution_mode": "base",
        "ensemble_mode": True
    }
)

print(response.json())
```

## 📊 Performance

### Benchmarks
- **Ensemble-Mode**: ~2.5s pro Bild (maximale Genauigkeit)
- **Fast-Mode**: ~0.8s pro Bild (optimierte Geschwindigkeit)
- **Durchsatz**: Bis zu 2500 tokens/sec auf A100-40G
- **Genauigkeit**: >95% für 8-stellige Nummern

### Ressourcennutzung
- **GPU-Speicher**: 8-16GB (abhängig vom Resolution-Mode)
- **CPU**: 4-8 Kerne empfohlen
- **RAM**: 16GB+ empfohlen

## 🔍 Monitoring

### Logs
- **Application Logs**: `logs/deepseek_ocr.log`
- **Error Logs**: `logs/errors.log`
- **Performance Logs**: `logs/performance.log`

### Metriken
```bash
# Performance-Metriken abrufen
curl http://localhost:8000/api/v1/metrics

# System-Status prüfen
curl http://localhost:8000/api/v1/health
```

## 🛠️ Entwicklung

### Projektstruktur
```
deepseek-ocr/
├── api/
│   ├── main.py              # FastAPI-Anwendung
│   └── endpoints.py         # API-Endpoints
├── core/
│   ├── deepseek_processor.py # Haupt-Processor-Klasse
│   ├── preprocessing.py     # Bildvorverarbeitung
│   └── ensemble.py          # Ensemble-Strategie
├── models/
│   └── response_models.py   # Pydantic-Modelle
├── utils/
│   ├── number_extraction.py # Nummernextraktion
│   ├── grounding.py        # Grounding-Processor
│   └── error_handling.py   # Error Handling
├── tests/
│   ├── unit/               # Unit Tests
│   ├── integration/       # Integration Tests
│   └── performance/       # Performance Tests
├── logs/                  # Log-Dateien
├── requirements.txt       # Dependencies
└── README.md             # Diese Datei
```

### Code-Qualität
```bash
# Code formatieren
black .

# Linting
flake8 .

# Type checking
mypy .
```

## 🚨 Troubleshooting

### Häufige Probleme

#### 1. CUDA-Fehler
```bash
# CUDA-Version prüfen
nvidia-smi

# PyTorch CUDA-Unterstützung prüfen
python -c "import torch; print(torch.cuda.is_available())"
```

#### 2. Modell-Ladefehler
```bash
# GPU-Speicher prüfen
nvidia-smi

# Modell-Download manuell
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('deepseek-ai/deepseek-ocr')"
```

#### 3. Memory-Fehler
- Reduziere Resolution-Mode (z.B. von "large" zu "base")
- Reduziere Batch-Size
- Verwende CPU-Fallback

#### 4. Performance-Probleme
- Prüfe GPU-Temperatur und Auslastung
- Verwende Fast-Mode für niedrige Latenz
- Optimiere Bildgröße vor Verarbeitung

## 📝 Changelog

### Version 1.0.0
- Initiale Implementierung
- DeepSeek-OCR Integration
- Ensemble- und Fast-Modi
- Grounding-basierte Lokalisierung
- Umfassende Bildvorverarbeitung
- REST-API mit FastAPI

## 🤝 Contributing

1. Fork das Repository
2. Erstelle einen Feature-Branch (`git checkout -b feature/amazing-feature`)
3. Committe deine Änderungen (`git commit -m 'Add amazing feature'`)
4. Push zum Branch (`git push origin feature/amazing-feature`)
5. Öffne einen Pull Request

## 📄 Lizenz

Dieses Projekt steht unter der MIT-Lizenz. Siehe [LICENSE](LICENSE) für Details.

## 🙏 Danksagungen

- [DeepSeek](https://github.com/deepseek-ai) für das DeepSeek-OCR Modell
- [vLLM](https://github.com/vllm-project/vllm) für die optimierte Inference-Engine
- [FastAPI](https://fastapi.tiangolo.com/) für das Web-Framework
- [OpenCV](https://opencv.org/) für die Bildverarbeitung

## 📞 Support

Bei Fragen oder Problemen:
- Erstelle ein [Issue](https://github.com/your-repo/deepseek-ocr/issues)
- Kontaktiere das Entwicklungsteam
- Konsultiere die [API-Dokumentation](http://localhost:8000/docs)

---

**Hinweis**: Dieses System ist für die Erkennung von 8-stelligen Nummern optimiert. Für andere OCR-Aufgaben können Anpassungen erforderlich sein.
