#!/usr/bin/env python3
"""
DeepSeek-OCR Setup und Installation Script

Dieses Skript automatisiert die Installation und Konfiguration
des DeepSeek-OCR Systems.
"""

import os
import sys
import subprocess
import platform
import shutil
from pathlib import Path
import argparse
import json
import time


class DeepSeekOCRSetup:
    """Setup-Klasse für DeepSeek-OCR"""
    
    def __init__(self):
        self.project_root = Path(__file__).parent
        self.python_version = sys.version_info
        self.platform_system = platform.system()
        self.cuda_available = self._check_cuda()
        
        # Konfiguration
        self.config = {
            "python_version": f"{self.python_version.major}.{self.python_version.minor}.{self.python_version.micro}",
            "platform": self.platform_system,
            "cuda_available": self.cuda_available,
            "conda_env_name": "deepseek-ocr",
            "model_path": "deepseek-ai/deepseek-ocr",
            "server_host": "0.0.0.0",
            "server_port": 8000,
            "log_level": "INFO"
        }
    
    def _check_cuda(self) -> bool:
        """Prüft CUDA-Verfügbarkeit"""
        try:
            result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            return result.returncode == 0
        except FileNotFoundError:
            return False
    
    def _check_python_version(self) -> bool:
        """Prüft Python-Version"""
        required_version = (3, 12)
        current_version = (self.python_version.major, self.python_version.minor)
        
        if current_version < required_version:
            print(f"❌ Python {required_version[0]}.{required_version[1]}+ erforderlich, "
                  f"aktuell: {current_version[0]}.{current_version[1]}")
            return False
        
        print(f"✅ Python {self.config['python_version']} erkannt")
        return True
    
    def _check_conda(self) -> bool:
        """Prüft Conda-Installation"""
        try:
            result = subprocess.run(['conda', '--version'], capture_output=True, text=True)
            if result.returncode == 0:
                print(f"✅ Conda gefunden: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        print("❌ Conda nicht gefunden. Bitte installiere Anaconda oder Miniconda.")
        return False
    
    def _check_gpu(self) -> bool:
        """Prüft GPU-Verfügbarkeit"""
        if self.cuda_available:
            try:
                result = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
                if result.returncode == 0:
                    print("✅ NVIDIA GPU mit CUDA-Unterstützung gefunden")
                    return True
            except FileNotFoundError:
                pass
        
        print("⚠️  Keine NVIDIA GPU gefunden. CPU-Modus wird verwendet.")
        return False
    
    def _create_conda_environment(self) -> bool:
        """Erstellt Conda-Environment"""
        print(f"\n📦 Erstelle Conda-Environment: {self.config['conda_env_name']}")
        
        try:
            # Prüfe ob Environment bereits existiert
            result = subprocess.run([
                'conda', 'env', 'list', '--json'
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                envs = json.loads(result.stdout)
                env_names = [env['name'] for env in envs.get('envs', [])]
                
                if self.config['conda_env_name'] in env_names:
                    print(f"✅ Environment {self.config['conda_env_name']} existiert bereits")
                    return True
            
            # Erstelle neues Environment
            cmd = [
                'conda', 'create', '-n', self.config['conda_env_name'],
                f'python={self.config["python_version"]}', '-y'
            ]
            
            result = subprocess.run(cmd, check=True)
            print(f"✅ Environment {self.config['conda_env_name']} erstellt")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Fehler beim Erstellen des Conda-Environments: {e}")
            return False
    
    def _install_pytorch(self) -> bool:
        """Installiert PyTorch mit CUDA-Unterstützung"""
        print("\n🔥 Installiere PyTorch...")
        
        try:
            if self.cuda_available:
                # CUDA 11.8 Version
                cmd = [
                    'pip', 'install', 'torch==2.6.0', 'torchvision==0.21.0',
                    '--index-url', 'https://download.pytorch.org/whl/cu118'
                ]
                print("📦 Installiere PyTorch mit CUDA 11.8 Unterstützung...")
            else:
                # CPU Version
                cmd = [
                    'pip', 'install', 'torch==2.6.0', 'torchvision==0.21.0',
                    '--index-url', 'https://download.pytorch.org/whl/cpu'
                ]
                print("📦 Installiere PyTorch CPU-Version...")
            
            subprocess.run(cmd, check=True)
            print("✅ PyTorch erfolgreich installiert")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Fehler bei PyTorch-Installation: {e}")
            return False
    
    def _install_vllm(self) -> bool:
        """Installiert vLLM"""
        print("\n⚡ Installiere vLLM...")
        
        try:
            if self.cuda_available:
                # CUDA 11.8 Version
                cmd = ['pip', 'install', 'vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl']
                print("📦 Installiere vLLM mit CUDA 11.8 Unterstützung...")
            else:
                # CPU Version (falls verfügbar)
                cmd = ['pip', 'install', 'vllm']
                print("📦 Installiere vLLM CPU-Version...")
            
            subprocess.run(cmd, check=True)
            print("✅ vLLM erfolgreich installiert")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Fehler bei vLLM-Installation: {e}")
            return False
    
    def _install_requirements(self) -> bool:
        """Installiert Requirements"""
        print("\n📋 Installiere Requirements...")
        
        requirements_file = self.project_root / "requirements.txt"
        
        if not requirements_file.exists():
            print("❌ requirements.txt nicht gefunden")
            return False
        
        try:
            cmd = ['pip', 'install', '-r', str(requirements_file)]
            subprocess.run(cmd, check=True)
            print("✅ Requirements erfolgreich installiert")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"❌ Fehler bei Requirements-Installation: {e}")
            return False
    
    def _install_flash_attention(self) -> bool:
        """Installiert Flash Attention"""
        print("\n⚡ Installiere Flash Attention...")
        
        try:
            cmd = ['pip', 'install', 'flash-attn==2.7.3', '--no-build-isolation']
            subprocess.run(cmd, check=True)
            print("✅ Flash Attention erfolgreich installiert")
            return True
            
        except subprocess.CalledProcessError as e:
            print(f"⚠️  Flash Attention Installation fehlgeschlagen: {e}")
            print("   Das System funktioniert auch ohne Flash Attention")
            return True  # Nicht kritisch
    
    def _create_directories(self) -> bool:
        """Erstellt notwendige Verzeichnisse"""
        print("\n📁 Erstelle Verzeichnisse...")
        
        directories = [
            "logs",
            "models",
            "data",
            "tests",
            "examples"
        ]
        
        try:
            for directory in directories:
                dir_path = self.project_root / directory
                dir_path.mkdir(exist_ok=True)
                print(f"✅ Verzeichnis erstellt: {directory}")
            
            return True
            
        except Exception as e:
            print(f"❌ Fehler beim Erstellen der Verzeichnisse: {e}")
            return False
    
    def _create_config_file(self) -> bool:
        """Erstellt Konfigurationsdatei"""
        print("\n⚙️  Erstelle Konfigurationsdatei...")
        
        config_file = self.project_root / "config.json"
        
        try:
            with open(config_file, 'w') as f:
                json.dump(self.config, f, indent=2)
            
            print(f"✅ Konfiguration gespeichert: {config_file}")
            return True
            
        except Exception as e:
            print(f"❌ Fehler beim Erstellen der Konfiguration: {e}")
            return False
    
    def _create_startup_script(self) -> bool:
        """Erstellt Startup-Skript"""
        print("\n🚀 Erstelle Startup-Skript...")
        
        if self.platform_system == "Windows":
            script_content = f"""@echo off
echo DeepSeek-OCR Server wird gestartet...
call conda activate {self.config['conda_env_name']}
python main.py
pause
"""
            script_file = self.project_root / "start_server.bat"
        else:
            script_content = f"""#!/bin/bash
echo "DeepSeek-OCR Server wird gestartet..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate {self.config['conda_env_name']}
python main.py
"""
            script_file = self.project_root / "start_server.sh"
        
        try:
            with open(script_file, 'w') as f:
                f.write(script_content)
            
            if self.platform_system != "Windows":
                os.chmod(script_file, 0o755)
            
            print(f"✅ Startup-Skript erstellt: {script_file}")
            return True
            
        except Exception as e:
            print(f"❌ Fehler beim Erstellen des Startup-Skripts: {e}")
            return False
    
    def _test_installation(self) -> bool:
        """Testet die Installation"""
        print("\n🧪 Teste Installation...")
        
        try:
            # Teste Import der Hauptmodule
            test_script = """
import sys
sys.path.append('.')

try:
    from core.deepseek_processor import DeepSeekOCRProcessor
    from core.preprocessing import ImagePreprocessor
    from utils.number_extraction import NumberExtractor
    print("✅ Alle Module erfolgreich importiert")
except ImportError as e:
    print(f"❌ Import-Fehler: {e}")
    sys.exit(1)

try:
    import torch
    print(f"✅ PyTorch {torch.__version__} verfügbar")
    if torch.cuda.is_available():
        print(f"✅ CUDA verfügbar: {torch.cuda.device_count()} Geräte")
    else:
        print("⚠️  CUDA nicht verfügbar")
except ImportError as e:
    print(f"❌ PyTorch nicht verfügbar: {e}")
    sys.exit(1)

try:
    import fastapi
    print(f"✅ FastAPI {fastapi.__version__} verfügbar")
except ImportError as e:
    print(f"❌ FastAPI nicht verfügbar: {e}")
    sys.exit(1)

print("✅ Installation erfolgreich getestet")
"""
            
            result = subprocess.run([
                sys.executable, '-c', test_script
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print(result.stdout)
                return True
            else:
                print(f"❌ Test fehlgeschlagen: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"❌ Fehler beim Testen: {e}")
            return False
    
    def _download_model(self) -> bool:
        """Lädt das DeepSeek-OCR Modell herunter"""
        print("\n🤖 Lade DeepSeek-OCR Modell herunter...")
        
        try:
            download_script = """
import sys
sys.path.append('.')

try:
    from transformers import AutoTokenizer, AutoModel
    print("Lade Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-ocr", trust_remote_code=True)
    print("✅ Tokenizer erfolgreich geladen")
    
    print("Lade Modell...")
    model = AutoModel.from_pretrained("deepseek-ai/deepseek-ocr", trust_remote_code=True)
    print("✅ Modell erfolgreich geladen")
    
except Exception as e:
    print(f"❌ Fehler beim Laden des Modells: {e}")
    sys.exit(1)

print("✅ Modell erfolgreich heruntergeladen")
"""
            
            result = subprocess.run([
                sys.executable, '-c', download_script
            ], capture_output=True, text=True, timeout=300)  # 5 Minuten Timeout
            
            if result.returncode == 0:
                print(result.stdout)
                return True
            else:
                print(f"❌ Modell-Download fehlgeschlagen: {result.stderr}")
                return False
                
        except subprocess.TimeoutExpired:
            print("❌ Modell-Download Timeout")
            return False
        except Exception as e:
            print(f"❌ Fehler beim Modell-Download: {e}")
            return False
    
    def setup(self, skip_model_download: bool = False) -> bool:
        """Führt das komplette Setup durch"""
        print("🚀 DeepSeek-OCR Setup gestartet")
        print("=" * 50)
        
        # System-Checks
        if not self._check_python_version():
            return False
        
        if not self._check_conda():
            return False
        
        self._check_gpu()
        
        # Installation
        if not self._create_conda_environment():
            return False
        
        if not self._create_directories():
            return False
        
        if not self._install_pytorch():
            return False
        
        if not self._install_vllm():
            return False
        
        if not self._install_requirements():
            return False
        
        if not self._install_flash_attention():
            return False
        
        # Konfiguration
        if not self._create_config_file():
            return False
        
        if not self._create_startup_script():
            return False
        
        # Tests
        if not self._test_installation():
            return False
        
        # Modell-Download (optional)
        if not skip_model_download:
            if not self._download_model():
                print("⚠️  Modell-Download fehlgeschlagen, aber Setup fortgesetzt")
        
        print("\n" + "=" * 50)
        print("🎉 DeepSeek-OCR Setup erfolgreich abgeschlossen!")
        print("\nNächste Schritte:")
        print(f"1. Aktiviere das Conda-Environment: conda activate {self.config['conda_env_name']}")
        print("2. Starte den Server:")
        
        if self.platform_system == "Windows":
            print("   start_server.bat")
        else:
            print("   ./start_server.sh")
        
        print("3. Öffne die API-Dokumentation: http://localhost:8000/docs")
        print("4. Führe Tests aus: python -m pytest tests/ -v")
        
        return True


def main():
    """Hauptfunktion"""
    parser = argparse.ArgumentParser(description="DeepSeek-OCR Setup Script")
    parser.add_argument(
        "--skip-model-download",
        action="store_true",
        help="Überspringe den Modell-Download (für Offline-Installation)"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Führe nur Tests durch (keine Installation)"
    )
    
    args = parser.parse_args()
    
    setup = DeepSeekOCRSetup()
    
    if args.test_only:
        print("🧪 Führe nur Tests durch...")
        success = setup._test_installation()
    else:
        success = setup.setup(skip_model_download=args.skip_model_download)
    
    if success:
        print("\n✅ Setup erfolgreich abgeschlossen!")
        sys.exit(0)
    else:
        print("\n❌ Setup fehlgeschlagen!")
        sys.exit(1)


if __name__ == "__main__":
    main()
