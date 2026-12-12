# Retinal Fundus Image Analysis for Early Systemic Disease Prediction

**[Open the live demo ↗](https://retinal-fundus-disease-prediction.vercel.app/)**

Upload a retinal fundus photograph to see the model’s top prediction and compare scores across seven categories. The application combines three deep learning models through a FastAPI backend and displays the results in React.

| Reported test accuracy | Macro F1 | Held-out test images |
|---:|---:|---:|
| 95.89% | 95.95% | 2,800 |

[Deployment](#deployment) · [Model pipeline](#model-pipeline) · [Run locally](#run-locally) · [API](#api) · [Training and evaluation](#training-and-evaluation) · [Team](#team)

> **Research use only.** The classifier always selects one of the seven labels, even for an unsuitable image. Its scores cannot establish a diagnosis or estimate personal disease risk. Use only authorized, de-identified sample images.

## Deployment

The [live application](https://retinal-fundus-disease-prediction.vercel.app/) runs in the browser without a local installation. Select a sample image, run the prediction, and review the ranked scores. The first request after a period of inactivity may take longer while the backend loads the models.

| Component | Platform | Responsibility |
|---|---|---|
| React and Vite | Vercel | Serves the upload form, image preview and results |
| FastAPI and PyTorch | Modal | Preprocesses each image and runs the three models on CPU |
| Model files | Private Hugging Face Hub repository | Stores the trained checkpoints and ensemble weights |
| Model cache | Modal Volume | Reuses downloaded files across container restarts |

The browser sends the selected image to FastAPI. The backend retrieves the model files from Hugging Face and returns the predicted label and all seven scores to the browser.

### Deployment configuration

- **Frontend** — Build from `frontend/` with `npm run build` and serve `dist/`. Set `VITE_API_URL` to the public backend origin without a trailing slash.
- **Backend** — Set `FRONTEND_URL` to the production Vercel origin for CORS. The Modal configuration requests two CPU cores and 4 GB of memory, with at most one container and automatic scaling to zero.
- **Credentials** — Store `HF_TOKEN` and `HF_REPO_ID` in the Modal secret `retinal-hf-secret`. Keep the token out of frontend variables and version control.
- **Verification** — Check that `GET /health` returns `"status": "ok"`, then submit a sample image through the deployed frontend to verify the complete request flow.

## Model pipeline

The [React interface](frontend/src/App.jsx) accepts a drag-and-drop upload. The [FastAPI backend](backend/main.py) enhances local contrast with CLAHE on the LAB lightness channel, crops to the largest detected contour when available, and prepares two image sizes with ImageNet normalization.

```mermaid
flowchart TD
    A["React image upload"] --> B["FastAPI POST /predict"]
    B --> C["Contrast enhancement and crop"]
    C --> D["224 × 224"]
    C --> E["384 × 384"]
    D --> F["ConvNeXt-Base"]
    D --> G["Swin-Small"]
    E --> H["EfficientNetV2-M"]
    F --> I["Weighted class scores"]
    G --> I
    H --> I
    I --> J["Top label and seven scores"]
```

| PyTorch model | Input | Ensemble weight | Checkpoint |
|---|---:|---:|---|
| ConvNeXt-Base | 224 × 224 | 42.11% | `convnext_best.pth` |
| EfficientNetV2-M | 384 × 384 | 31.58% | `efficientv2_best.pth` |
| Swin-Small | 224 × 224 | 26.32% | `swin_best.pth` |

The API combines each model's softmax probabilities using the [full-precision weights](backend/models/ensemble_weights.json). The highest combined score determines the returned label. The displayed weights are rounded.

**Output categories in API order**

1. Age-related macular degeneration (AMD)
2. Cataract
3. Diabetic retinopathy (DR)
4. Glaucoma
5. Hypertensive retinopathy
6. Normal fundus
7. Pathological myopia

## Run locally

The application was tested with Python 3.13 on Windows. Install Python and Node.js with npm. Running predictions requires the model files only. The training dataset is optional.

### 1. Open the project

From your local copy of the source code, open the project root containing `backend/`, `frontend/` and `notebook/`. Run the following commands from that directory.

### 2. Add the checkpoints

Choose one of the following options.

- **Local files** — Place the three trusted checkpoints from the [training run](https://www.kaggle.com/code/shubhamprakash1751/retinal-fundus-kaggle/output) in `backend/models/` alongside `ensemble_weights.json`. The checkpoints total approximately 759 MB. Use the exact filenames in the model table.
- **Authorized Hub access** — If the local set is incomplete, [the model loader](backend/model_files.py) retrieves a complete snapshot from Hugging Face. Set `HF_REPO_ID` and a read-only `HF_TOKEN` in `backend/.env`. This option requires access to the private model repository.

### 3. Start the API

The following commands use CPU inference on Windows. The backend also supports CUDA with a compatible PyTorch installation.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --port 8000
```

**macOS or Linux**

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn main:app --app-dir backend --port 8000
```

Open [the health endpoint](http://localhost:8000/health). Check that the JSON contains `"status": "ok"`. The server can start even when the models fail to load. If the status is `models_not_loaded`, check the terminal for the first loading error and verify the checkpoint paths.

### 4. Start the frontend

Keep the backend running. Open a second terminal at the project root. For local testing, set `VITE_API_URL=http://localhost:8000` in `frontend/.env`.

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Choose a sample image and run the prediction. If Vite selects another port, free port 5173 or update the backend's allowed origins.

## API

Explore the [interactive API documentation](http://localhost:8000/docs) while the server is running.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Returns model readiness, compute device and class names |
| POST | `/predict` | Accepts a multipart image field named `file` and returns the prediction, confidence, full name, display color and all class scores |

To test without the frontend, open the interactive documentation, expand **POST /predict**, select **Try it out**, choose an image and click **Execute**. A 503 response means the models did not load.

## Training and evaluation

The [training notebook](notebook/retinal.ipynb) uses PyTorch, timm, Albumentations, weighted sampling and focal loss. It optimizes the ensemble weights on validation macro F1 using Nelder–Mead.

| Documented split | Images | Purpose |
|---|---:|---|
| Training | 22,400 | Fit individual models |
| Validation | 2,800 | Select checkpoints and tune ensemble weights |
| Test | 2,800 | Evaluate the ensemble |
| **Total** | **28,000** | |

The two resolutions represent the same examples. Before retraining, verify that the image order and class mapping match across both resolutions and that the training class order matches the API.

The project reports 95.89% accuracy and 95.95% macro F1. The notebook evaluates both standard inference and test-time augmentation (TTA). The reported figures do not specify which mode produced them. The web API uses standard inference.

### Data and training resources

- [Preprocessed Kaggle dataset](https://www.kaggle.com/datasets/shubhamprakash11/processed-dataset2) · Used by the training notebook
- [Original fundus image dataset](https://www.kaggle.com/datasets/shubhamprakash11/retinal-fundus-images) · Source images
- [Kaggle notebook outputs](https://www.kaggle.com/code/shubhamprakash1751/retinal-fundus-kaggle/output) · Saved model checkpoints

For training, attach the preprocessed dataset in Kaggle and adjust the notebook's `PROC` and `DATA_ROOT` paths to the directory containing `224/` and `384/`. Each resolution needs `train/`, `val/` and `test/` subdirectories. The notebook writes model files to `/kaggle/working/models/`. Review the dataset owners' terms before reusing or redistributing the data.

## Team

Developed by **Vaibhav Tiwari, Shubham Prakash, Soharab Ali and Sumit Shukla** under the guidance of Mr. Param Goel, Assistant Professor.

| Academic details | |
|---|---|
| Project | *Retinal Fundus Image Analysis for Early Systemic Disease Prediction* |
| Programme | B.Tech in Computer Science and Engineering, 2025–2026 |
| Institution | United Institute of Technology, Prayagraj |
