"""Resolve the retinal ensemble without importing PyTorch."""
import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
KEYS = ("convnext", "efficientv2", "swin")
FILES = tuple(f"{key}_best.pth" for key in KEYS) + ("ensemble_weights.json",)


def missing_files(folder):
    return [f for f in FILES if not (folder / f).is_file()
            or (folder / f).stat().st_size == 0]


def resolve_models():
    load_dotenv(BASE / ".env")
    folder = BASE / "models"
    if missing_files(folder):
        from huggingface_hub import snapshot_download

        repo = os.getenv("HF_REPO_ID")
        token = os.getenv("HF_TOKEN")
        if not repo or not token:
            raise RuntimeError("Missing local models. Set HF_REPO_ID and HF_TOKEN in backend/.env or server secrets.")
        # Use one complete snapshot so local and remote files never get mixed.
        folder = Path(snapshot_download(
            repo_id=repo, token=token, revision=os.getenv("HF_REVISION") or "main",
            allow_patterns=list(FILES),
        ))
        missing = missing_files(folder)
        if missing:
            raise FileNotFoundError("Missing or empty model files: " + ", ".join(missing))
    weights = json.loads((folder / FILES[-1]).read_text(encoding="utf-8"))
    values = [float(weights[key]) for key in KEYS]
    if not all(math.isfinite(x) and x >= 0 for x in values) or not math.isclose(sum(values), 1, abs_tol=1e-5):
        raise ValueError("Expected nonnegative ensemble weights summing to 1.")
    return folder


if __name__ == "__main__":
    folder = resolve_models()
    print("Source:", "local models" if folder == BASE / "models" else "Hugging Face cache")
    for name in FILES:
        print(name, (folder / name).stat().st_size, "bytes")
    print("All four files found. Ensemble weights validated.")
