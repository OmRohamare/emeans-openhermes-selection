"""E-Means-Guided Data Selection for Efficient LLM Fine-Tuning."""

import os

# Prevent transformers from eagerly importing TensorFlow/Keras 3 on PyTorch-only pipelines
# (common pitfall on both Windows and Google Colab runtimes).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = "0.1.0"
