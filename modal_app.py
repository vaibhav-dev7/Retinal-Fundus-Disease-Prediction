"""Place in retinal-app/ beside backend/ and frontend/. Deploy from that folder."""
from pathlib import Path
import modal

backend = Path(__file__).resolve().parent / "backend"
app = modal.App("retinal-fundus-api")
secret = modal.Secret.from_name(
    "retinal-hf-secret", required_keys=["HF_TOKEN", "HF_REPO_ID"]
)
cache = modal.Volume.from_name("retinal-model-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("libgomp1")
    .pip_install("torch>=2.6", "torchvision>=0.21",
                 index_url="https://download.pytorch.org/whl/cpu")
    .pip_install_from_requirements(str(backend / "requirements.txt"))
    .env({
    "HF_HUB_CACHE": "/cache/hub",
    "OMP_NUM_THREADS": "2",
    "FRONTEND_URL": "https://retinal-fundus-disease-prediction.vercel.app"
})
    .add_local_file(str(backend / "main.py"), "/opt/retinal/main.py")
    .add_local_file(str(backend / "model_files.py"), "/opt/retinal/model_files.py")
)


@app.function(
    image=image,
    secrets=[secret],
    volumes={"/cache": cache},
    cpu=2,
    memory=4096,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    startup_timeout=900,
    timeout=300,
)
@modal.asgi_app()
def api():
    import sys
    sys.path.insert(0, "/opt/retinal")
    from main import app as fastapi_app, health

    if health().get("status") != "ok":
        raise RuntimeError("Model loading failed. Check the preceding backend log.")
    cache.commit()
    return fastapi_app
