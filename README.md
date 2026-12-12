# Retinal Fundus Disease Classification

A React and FastAPI application that classifies a retinal fundus photograph into one of seven categories. The interface previews the uploaded image and displays the top prediction alongside scores for all seven classes.

**Team lead and repository maintainer** · [Vaibhav Tiwari](https://github.com/vaibhav-dev7) · [LinkedIn](https://www.linkedin.com/in/vaibhav-tiwari-dev)

**Reported test results** · 95.89% accuracy · 95.95% macro F1 · 2,800 held-out images

[Run locally](#run-locally) · [Model pipeline](#model-pipeline) · [Training and evaluation](#training-and-evaluation) · [Team](#team)

> Academic research prototype. The model assigns one of seven labels even when the image is unsuitable. Scores do not establish a diagnosis or a person's risk of systemic disease. Use only authorized, de-identified sample images.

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

You need Git, Python 3.11, Node.js with npm, and the three trained checkpoints. **The training dataset is optional for running the app.** The backend selects CUDA when available and otherwise uses the CPU.

### 1. Clone this repository

```bash
git clone https://github.com/vaibhav-dev7/Retinal-Fundus-Disease-Prediction.git
cd Retinal-Fundus-Disease-Prediction
```

### 2. Add the checkpoints

Download the three `.pth` files listed above from the team's [Kaggle notebook output](https://www.kaggle.com/code/shubhamprakash1751/retinal-fundus-kaggle/output). Kaggle may ask you to sign in. Use trusted checkpoints from the matching training run.

Place the files directly in `backend/models/` alongside the existing `ensemble_weights.json`. The three checkpoints total approximately 759 MB and are excluded from Git. Keep the exact filenames, including `efficientv2_best.pth`.

### 3. Start the API

From the repository root, choose the commands for your operating system.

**Windows PowerShell**

```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --port 8000
```

**macOS or Linux**

```bash
cd backend
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn main:app --port 8000
```

Open [the health endpoint](http://localhost:8000/health). Check that the JSON contains `"status": "ok"`. The server can start even when the models fail to load. If the status is `models_not_loaded`, check the terminal for the first loading error and verify the checkpoint paths.

### 4. Start the frontend

Keep the backend running. Open a second terminal at the repository root.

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

**B.Tech final-year project** · Computer Science and Engineering, United Institute of Technology, Prayagraj · 2025–2026

Academic title · *Retinal Fundus Image Analysis for Early Systemic Disease Prediction*

[Vaibhav Tiwari](https://github.com/vaibhav-dev7) led the four-student team and maintains this repository. Shubham Prakash, Soharab Ali and Sumit Shukla collaborated on the project under the guidance of Mr. Param Goel, Assistant Professor.

This repository preserves the [original team repository](https://github.com/5hupra/Retinal-Fundus-Classifier) history. The dataset and checkpoint links point to the team's existing Kaggle resources.
