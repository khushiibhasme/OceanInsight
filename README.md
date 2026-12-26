# 🌊 OceanInsight

**AI-powered marine microscopy analysis and biodiversity intelligence**

> See what the model knows. Discover what it doesn't.

**[Try the live demo →](https://oceaninsight-42d0.onrender.com)** · [Model card](ai/models/MODEL_CARD.md) · [Deployment guide](docs/DEPLOYMENT.md)

The hosted demo is read-only and uses six bundled example observations. No account is needed. On Render's free tier, the first request after inactivity may take a minute or longer. To upload and analyse your own images, run the full application locally.

## About the project

Manual microscopy analysis is time-consuming, and an image classifier can give a confident label even when the organism is unfamiliar. OceanInsight combines computer vision, a trained phytoplankton classifier, evidence-based uncertainty assessment and human verification in one research workflow.

Rather than treating every prediction as correct, it shows the evidence behind each prediction, highlights uncertain observations and helps researchers explore recurring visual patterns. Those patterns are candidates for review, not claims of newly discovered species.

## Features

| Feature | What it does |
|---|---|
| Image analysis | Validate and analyse single-organism images, full microscope frames, batches or USB microscope captures. |
| AI classification | Identify 11 trained phytoplankton classes with a fine-tuned ResNet-18 classifier exported to ONNX. |
| Knowledge boundary | Explain weak evidence using confidence, similarity, reference density, margin and image quality. |
| Visual discovery | Explore observations using feature embeddings, PCA, DBSCAN and historical similarity matches. |
| Human verification | Confirm, relabel, reject or escalate uncertain observations while preserving the original prediction. |
| Analytics and reporting | Compare samples over time, inspect quality and domain shift, and generate PDF reports. |
| Authentication | Register and sign in locally; use password hashing, session cookies, CSRF protection and owner-scoped data access. |
| Portfolio demo | Explore an isolated read-only set of example observations without creating an account. |

## System architecture

```mermaid
flowchart TD
    A[Microscope image or batch] --> B[Validation and image quality]
    B --> C[Whole image or classical object detection]
    C --> D[ResNet-18 ONNX classification]
    C --> E[Visual feature embeddings]
    D --> F[Confidence and knowledge boundary]
    E --> F
    E --> G[PCA and DBSCAN discovery]
    F --> H[Human verification]
    G --> H
    H --> I[Verified reference library]
    I -. Reference comparisons .-> F
    F --> J[Analytics and PDF reports]
    H --> J
    J --> K[FastAPI dashboard]
```

Small inputs can be classified as one organism. For larger frames, a classical computer vision detector identifies candidate regions before classification. The network itself is a classifier, not an object detector.

The default embedding combines HOG, HSV, LBP and shape descriptors into a 435-dimensional feature vector. Similarity and neighbourhood evidence support uncertainty assessment and visual discovery. Only human-verified observations become reference material. On a fresh installation, knowledge-boundary results can be `UNRESOLVED` until a reference library exists.

See [architecture and code](docs/AUDIT_1_ARCHITECTURE_AND_CODE.md), [novelty detection](docs/NOVELTY_DETECTION.md), [discovery](docs/DISCOVERY.md) and [verification](docs/VERIFICATION.md) for implementation details.

## Model evaluation

The bundled classifier, **phyto11-resnet18 v1.0.0**, was fine-tuned on 11 classes of single-organism phytoplankton images and evaluated on a held-out test split.

| Measure | Result |
|---|---:|
| Total usable images | 48,194 |
| Training / validation / test images | 33,738 / 7,228 / 7,228 |
| Test accuracy | 99.39% |
| Balanced accuracy | 99.46% |
| Macro precision | 99.13% |
| Macro recall | 99.46% |
| Macro F1-score | 99.29% |

See the [confusion matrix and additional evaluation files](ai/models/evaluation/) for detailed results.

These are the recorded results for the exported model on the project's held-out image split, not accuracy measured on arbitrary microscope samples. The split is by image rather than independent water sample because the source filenames contain no sample identifiers. Generalisation to other instruments and environmental conditions has not been established.

The model has only 11 trained classes. Its calibrated confidence threshold of 0.90 results in 64 of the 7,228 test images being displayed as Unknown; high confidence is not proof of taxonomic identity or reliable out-of-distribution detection. The selected demo examples are not an accuracy test.

For class-level metrics, calibration, dataset provenance, limitations and evaluation methodology, read the [full model card](ai/models/MODEL_CARD.md) and [scientific validation audit](docs/AUDIT_2_SCIENTIFIC_VALIDATION.md).

## Technology stack

| Layer | Technologies |
|---|---|
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Backend | Python, FastAPI, Uvicorn, SQLAlchemy |
| AI and computer vision | OpenCV, NumPy, Pillow, ResNet-18, ONNX |
| Visual analysis | Handcrafted HOG/HSV/LBP/shape features, cosine similarity, PCA, DBSCAN |
| Database | SQLite locally; MySQL supported through configuration |
| Authentication | Argon2 password hashing, server-side sessions and CSRF checks |
| Reports and testing | ReportLab, pytest |
| Hosting | Render (read-only portfolio demo) |

## Run locally

Use Python **3.13.7**, the version pinned for deployment. The application serves its frontend and API together; no separate Node.js frontend server is required.

### Windows 10 / 11

Clone this repository and open a PowerShell terminal in the project folder:

```powershell
git clone https://github.com/khushiibhasme/OceanInsight.git
cd OceanInsight
.\setup.bat
.\run.bat
```

`setup.bat` creates the virtual environment, installs dependencies and prepares the database. `run.bat` starts the app at **http://127.0.0.1:8000**.

If port 8000 is already being used by an older running server, stop that server first, or run the new one on port 8001:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Then open http://127.0.0.1:8001.

### macOS / Linux

```bash
git clone https://github.com/khushiibhasme/OceanInsight.git
cd OceanInsight
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python -m backend.init_db
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Try image analysis

1. Create a local account and sign in.
2. Open **Analyze**.
3. Upload a suitable microscopy image, or try a bundled image from [docs/examples/phyto](docs/examples/phyto).
4. Explore the predicted label, confidence, image quality, uncertainty and detection crops.

The trained model is bundled with the project, and OpenCV runs it without additional training dependencies. If a registered model is unavailable, the application uses the configured classical fallback; morphology-based labels are provisional and have no measured classifier accuracy.

### Run tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

On macOS/Linux, run `python -m pytest tests -v` inside the activated virtual environment. The suite includes AI and API tests, authentication, CSRF, user-data isolation, protected media and the portfolio demo. Use isolated test databases and synthetic data rather than real research records.

## Project structure

```text
OceanInsight/
├── ai/              # Detection, classification, embeddings and training
│   ├── models/      # ONNX model, model card and evaluation
│   └── training/    # Dataset preparation, training and evaluation scripts
├── backend/         # FastAPI routes, authentication, services and database models
├── frontend/        # Landing page, dashboard, JavaScript and styles
├── database/        # Database setup and schema documentation
├── data/            # Assessment rules and synthetic data tools
├── docs/            # Technical documentation and bundled examples
├── tests/           # AI, API, authentication and isolation tests
├── render.yaml      # Render Free blueprint
├── requirements.txt
├── .env.example
├── setup.bat
└── run.bat
```

Local uploads, generated reports, database files, passwords and real environment values should not be committed.

## Configuration and deployment

All settings use the `OI_` environment variable prefix. Copy `.env.example` to `.env` for local development. Keep any real secrets out of Git.

| Setting | Purpose |
|---|---|
| `OI_DB_ENGINE` | Database engine; defaults to SQLite. |
| `OI_ALLOW_REGISTRATION` | Enable local signup, or disable account creation on ephemeral hosting. |
| `OI_DEMO_ENABLED` | Enable the read-only portfolio demo. |
| `OI_COOKIE_SECURE` | Use secure session cookies over HTTPS in production. |
| `OI_MAX_UPLOAD_MB` | Limit upload size. |
| `OI_MAX_CONCURRENT_ANALYSES` | Limit simultaneous analysis jobs. |

The public Render Free deployment intentionally disables registration and uses the isolated demo. Its local filesystem is ephemeral, so it must not be used as durable storage for accounts, user images or research records.

For persistent production use, configure a managed database, persistent media/report storage, HTTPS and appropriate access controls. See [DEPLOYMENT.md](docs/DEPLOYMENT.md) for the Render blueprint, environment variables and production checklist.

## Limitations and responsible use

- The classifier knows only 11 classes; unfamiliar organisms, bubbles and debris may still receive a class label.
- Counts describe detected objects in an image, not population density. Overlapping organisms and large frames can lead to undercounting.
- Visual similarity is not taxonomic identity. A novelty cluster identifies a recurring visual pattern, not a confirmed new species.
- Domain-shift indicators compare imaging statistics and are not independently validated biological conclusions.
- Confidence and knowledge-boundary thresholds are engineering defaults, not scientific guarantees.
- Human or expert review is essential before accepting labels or drawing research conclusions.

## Further documentation

- [Model card and evaluation](ai/models/MODEL_CARD.md)
- [Training your own classifier](docs/TRAINING.md)
- [Model transparency](docs/MODEL_TRANSPARENCY.md)
- [Domain shift](docs/DOMAIN_SHIFT.md)
- [Human verification](docs/VERIFICATION.md)
- [Active learning](docs/ACTIVE_LEARNING.md)
- [Deployment and security](docs/DEPLOYMENT.md)
- [Production readiness audit](docs/AUDIT_4_PRODUCTION_READINESS.md)
- [Changelog](CHANGELOG.md)

## License and data attribution

The application code is licensed under the [MIT License](LICENSE). Vendored libraries, fonts, pretrained weights, the trained classifier and dataset images have separate terms; see their respective license notices.

The training dataset was supplied by the project group. Its exact source and redistribution license have not yet been confirmed. The images resemble the SYKE-plankton_IFCB_2022 dataset; this attribution is provisional, not a confirmed identification. Confirm the dataset's source, citation and permission to redistribute the example images and trained model before further public distribution. See the [model card](ai/models/MODEL_CARD.md) and [example image provenance](docs/examples/phyto/README.md).
