"""Project package.

C: is nearly full, so all Hugging Face / PyTorch downloads and caches are
kept inside the project folder on D:. Set here so every module that imports
from src (embeddings, fine-tuning) picks it up before transformers loads.
"""
import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(_ROOT / ".hf_cache"))
os.environ.setdefault("TORCH_HOME", str(_ROOT / ".hf_cache" / "torch"))
