"""Configurações portáveis do pipeline de voz."""

import os
import platform
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SYSTEM = platform.system()

if SYSTEM == "Darwin":
    # Configuração conservadora para evitar falta de memória no Metal.
    DEFAULT_STT_DEVICE = "cpu"
    DEFAULT_STT_COMPUTE_TYPE = "int8"
    DEFAULT_LLM_GPU_LAYERS = 0
elif SYSTEM == "Windows":
    DEFAULT_STT_DEVICE = "cpu"
    DEFAULT_STT_COMPUTE_TYPE = "int8"
    DEFAULT_LLM_GPU_LAYERS = 0
else:
    # Linux: assume CUDA quando disponível.
    DEFAULT_STT_DEVICE = "cuda"
    DEFAULT_STT_COMPUTE_TYPE = "float16"
    DEFAULT_LLM_GPU_LAYERS = -1


STT_DEVICE = os.getenv("STT_DEVICE", DEFAULT_STT_DEVICE)
STT_COMPUTE_TYPE = os.getenv("STT_COMPUTE_TYPE", DEFAULT_STT_COMPUTE_TYPE)
LLM_GPU_LAYERS = int(os.getenv("LLM_GPU_LAYERS", str(DEFAULT_LLM_GPU_LAYERS)))

WHISPER_MODEL_PATH = BASE_DIR / "modelos"
LLM_MODEL_PATH = "C:\\Users\\airto\\.lmstudio\\models\\lmstudio-community\\gemma-3-4b-it-GGUF\\gemma-3-4b-it-Q4_K_M.gguf"
PIPER_MODEL_PATH = BASE_DIR / "pt-BR-razo-medium.onnx"
