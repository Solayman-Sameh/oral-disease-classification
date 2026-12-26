# Oral Disease Image Classification

Classifies intraoral photos into six dental conditions and wraps the deployed ResNet50 model in a bilingual English/Arabic Gradio app.

## What it does

Upload a photo of teeth or gums (or click one of six sample images), press **Classify**, and read ranked softmax confidence scores across Calculus, Caries, Gingivitis, Hypodontia, Mouth Ulcer, and Tooth Discoloration. A toggle switches the interface, labels, and score bars between English (LTR) and Arabic (RTL) without running the model a second time. I built this for Sprint 02, Project 01 of the Instant AI & Data Analysis training program as an educational prototype, not a medical diagnostic tool. There is no "healthy" or "unknown" class, so a clean smile or a coffee mug will still get sorted into one of six dental problems.

## Demo

![Oral Disease Classifier desktop interface in English](media/gradio-english.jpg)

![Oral Disease Classifier mobile interface in Arabic RTL](media/gradio-arabic-mobile.jpg)

Also in `media/`: [walkthrough video](media/oral-disease-demo.mp4) and [preview thumbnail](media/demo-preview.jpg).

## Installation

Requirements:

- Python 3.11 for running the web app locally (the Kaggle training notebook ran on Python 3.13.16 with PyTorch `2.11.0+cu130` and torchvision `0.26.0+cu130`)
- Dependencies in `requirements.txt` (`torch==2.5.1`, `torchvision==0.20.1`, `gradio==6.30.0`, `Pillow==12.3.0`, `numpy==2.4.6`; Linux installs CPU wheels automatically)

Clone the repository and install dependencies into a virtual environment. The deployed checkpoint (`models/fine-tuned/best.pt`, 94.4 MB) is tracked in Git.

Windows (PowerShell):

```powershell
git clone https://github.com/Solayman-Sameh/oral-disease-classification.git
cd oral-disease-classification
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If Windows hits a path-length error during setup, clone to a shorter path such as `C:\projects\oral-app`.

macOS/Linux:

```bash
git clone https://github.com/Solayman-Sameh/oral-disease-classification.git
cd oral-disease-classification
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

```bash
python -m oral_app.app
```

Open `http://127.0.0.1:7860`. You should see the `Oral Disease Classifier` page with an upload box (`JPG, PNG or WebP · up to 10 MB · longest side up to 4,472 px`), six example thumbnails, **Classify** and **Clear** buttons, an `EN` / `العربية` toggle, and a collapsed **About this model** panel.

## Project structure

```text
oral-disease-classification/
├── LICENSE                                  # MIT license for code
├── README.md                                # this file
├── requirements.txt                         # inference and Gradio dependencies
├── media/                                   # UI screenshots and walkthrough video
├── models/
│   └── fine-tuned/
│       ├── best.pt                          # deployed ResNet50 weights (94.4 MB)
│       ├── class_to_idx.json                # six-class label index map
│       ├── model_comparison.csv             # comparison table from the deployed model's run
│       └── selected_model.json              # winning trial record for best.pt
├── notebooks/
│   └── full-pipeline.ipynb                  # the one notebook left standing after cleanup
└── oral_app/
    ├── __init__.py
    ├── app.py                               # Gradio UI, queue, and language switching
    ├── inference.py                         # SHA-256 check, preprocessing, prediction
    ├── translations.py                      # English/Arabic copy and score thresholds
    └── assets/
        ├── model_info.json                  # metrics and checksums read by the app
        ├── style.css                        # theme, layout, and RTL styling
        ├── examples/                        # six sample photos and manifest.json
        └── fonts/                           # bundled Manrope and IBM Plex Sans Arabic fonts
```

## Configuration

| Variable | What it does | Default |
|---|---|---|
| `ORAL_MODEL_PATH` | Path to a `best.pt` checkpoint | `models/fine-tuned/best.pt`, then `models/best.pt` |
| `ORAL_CPU_THREADS` | PyTorch CPU threads for inference (clamped `1` to `4`) | `2` |
| `GRADIO_SERVER_NAME` | Bind host address | `127.0.0.1` locally, `0.0.0.0` when `SPACE_ID` is set |
| `GRADIO_SERVER_PORT` | HTTP port for the Gradio server | `7860` |
| `GRADIO_ANALYTICS_ENABLED` | Gradio telemetry toggle | `False` |

## Dataset

The source dataset is [Oral Diseases on Kaggle](https://www.kaggle.com/datasets/salmansajid05/oral-diseases). `notebooks/full-pipeline.ipynb` excludes the YOLO detection folder and skips any subfolder whose path contains `augment`, leaving 5,563 readable images across the six classification directories. Exact pixel hashing (`pixel_sha256`) removes 1,665 identical copies down to 3,898 unique decoded images, then drops 392 label-conflicting exact-hash groups down to 3,506 candidates. An 8-orientation perceptual hash scan flags 4,978 rotated or mirrored similar pairs (`identity`: 1,961, `mirror`: 1,331, `mirror_rotate180`: 1,312, `rotate180`: 374) and removes 58 conflicting images, leaving **3,448 eligible images** in **1,812 independent families**.

Splitting 70/15/15 by family keeps related images in the same partition: **2,415 train**, **518 validation**, **515 test**. Class totals are Hypodontia (1,215), Gingivitis (1,207), Calculus (422), Mouth Ulcer (243), Caries (191), and Tooth Discoloration (170). Preprocessing converts to RGB after EXIF rotation, pads to a black square (`PadToSquare` in the notebook, `PadSquare` in `oral_app/inference.py`), resizes bilinearly to 224x224, and applies ImageNet normalization. Patient independence and clinical label accuracy are unverified.

## Approach

`notebooks/full-pipeline.ipynb` trains five architectures on the same family-grouped split: a small from-scratch CNN (`CustomCNN`, 94,246 parameters) and four ImageNet-pretrained backbones (`EfficientNet-B0`, `MobileNetV3-Large`, `ResNet50`, `ResNet101`). Each model runs two trials (`lr=0.001` with `dropout=0.3`, and `lr=0.0003` with `dropout=0.4`) with AdamW, cosine annealing, weighted cross-entropy loss for class imbalance, FP16 mixed precision, and DDP across two Tesla T4 GPUs. `train_trial()` sets `seed=42` plus `cudnn.deterministic=True`, `cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`, and seeded `DataLoader` workers. Final selection uses validation macro-F1 before touching the test set.

## Results

Metrics for the deployed checkpoint in `models/fine-tuned/best.pt` (`models/fine-tuned/model_comparison.csv`, batch-1 GPU latency in FP32 on `cuda:0`; 3,448-image clean split):

| Architecture | Selected trial | Val macro-F1 | Test macro-F1 | Test accuracy | Parameters | Batch-1 median (ms) |
|---|---|---:|---:|---:|---:|---:|
| ResNet50 | `resnet50_trial1` (epoch 9) | **0.9047** | **0.8717** | 91.84% | 23.52M | 5.86 |
| ResNet101 | `resnet101_trial1` | 0.8892 | 0.8703 | **92.43%** | 42.51M | 11.06 |
| MobileNetV3-Large | `mobilenet_v3_large_trial1` | 0.8668 | 0.8624 | 91.65% | 4.21M | 5.91 |
| EfficientNet-B0 | `efficientnet_b0_trial1` | 0.8670 | 0.8244 | 88.93% | 4.02M | 8.01 |
| Custom CNN | `custom_cnn_trial1` | 0.5355 | 0.5105 | 61.55% | 0.09M | 0.86 |

Per-class test breakdown for the deployed ResNet50 (`oral_app/assets/model_info.json`):

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Hypodontia | 0.952 | 0.973 | 0.962 | 182 |
| Gingivitis | 0.954 | 0.917 | 0.935 | 181 |
| Mouth Ulcer | 0.941 | 0.889 | 0.914 | 36 |
| Calculus | 0.851 | 0.905 | 0.877 | 63 |
| Tooth Discoloration | 0.840 | 0.840 | 0.840 | 25 |
| Caries | 0.690 | 0.714 | 0.702 | 28 |

ResNet50 won validation macro-F1 (0.9047 vs ResNet101's 0.8892) with roughly half the parameters, and MobileNetV3-Large came close on accuracy (91.65%) with 4.21M parameters. Caries is the weakest class with 28 test images.

The consolidated deterministic rerun saved inside `notebooks/full-pipeline.ipynb` (same 3,448-image split, PyTorch `2.11.0+cu130`, `cudnn.deterministic=True`, and seeded `DataLoader` workers) produced slightly different numbers:

| Architecture | Selected trial | Best epoch | Val macro-F1 | Test macro-F1 | Test accuracy | Trial duration (min) |
|---|---|---:|---:|---:|---:|---:|
| ResNet101 | Trial 1 (`lr=0.001`, `dropout=0.3`) | 6 | **0.9139** | 0.8778 | 91.84% | 2.78 |
| ResNet50 | Trial 1 (`lr=0.001`, `dropout=0.3`) | 6 | 0.9065 | **0.8993** | **93.59%** | 2.07 |
| EfficientNet-B0 | Trial 1 (`lr=0.001`, `dropout=0.3`) | 10 | 0.8670 | 0.8184 | 87.96% | 2.20 |
| MobileNetV3-Large | Trial 1 (`lr=0.001`, `dropout=0.3`) | 9 | 0.8589 | 0.8596 | 91.46% | 2.07 |
| Custom CNN | Trial 1 (`lr=0.001`, `dropout=0.3`) | 14 | 0.5362 | 0.5171 | 61.75% | 2.71 |

In that rerun, ResNet101 edged out ResNet50 on validation macro-F1 (0.9139 vs 0.9065) while ResNet50 scored higher on the test set (93.59% accuracy, 0.8993 macro-F1). Checkpoints saved by `notebooks/full-pipeline.ipynb` use different dict keys (`model_state_dict`, `config`, `classes`, `epoch`, `metrics`) than `oral_app/inference.py` checks (`state_dict`, `class_to_idx`, `preprocessing`, `manifest_sha256`, plus SHA-256 verification), so the deployed app keeps using the verified ResNet50 checkpoint in `models/fine-tuned/best.pt`.

## Reproducing the results

1. Import `notebooks/full-pipeline.ipynb` into a new Kaggle notebook.
2. Attach the [Oral Diseases](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) dataset under **Input -> DATASETS** (importing an `.ipynb` clears attached inputs).
3. In **Session options**, select **GPU T4 x2** (required for `--nproc-per-node=2`) and turn **Internet** **On** (required to download pretrained ImageNet weights).
4. Click **Run All** from top to bottom (`write_worker` reads IPython's executed cell history `In`).

Training runs with `seed=42` and takes 2.07 to 3.04 minutes per trial across the 10 trials on two Tesla T4 GPUs. Exact bit-for-bit replay years later still depends on Kaggle keeping the same dataset mount path (`/kaggle/input/datasets/salmansajid05/oral-diseases`) and compatible Python/PyTorch/CUDA containers.

## API endpoints

`oral_app/app.py` registers these Gradio endpoints (plus private handlers `image_changed` and `select_example`). Uploads are capped at 10 MB and 4,472 px on the longest side.

| Endpoint | Behavior |
|---|---|
| `classify` | Runs preprocessing and ResNet50 inference on the uploaded image, returning six sorted scores |
| `clear` | Resets the uploaded image, prediction state, results panel, and gallery selection |
| `language` | Switches between `"en"` and `"ar"` and re-renders existing scores without re-running the model |

## Deployment

Live demo links from the deployed Gradio app: [Hugging Face Space](https://huggingface.co/spaces/Solayman-Sameh/oral-disease-classifier) and [direct web app](https://solayman-sameh-oral-disease-classifier.hf.space/).

## What I learned

Skipping the `augment` subfolders by hand mattered more than any hyperparameter tweak. When a later rerun accidentally pulled those 6,757 pre-augmented images into the scan, accuracy shot up past 98% purely from leakage across splits because perceptual hashing only catches exact, mirrored, and 180-degree duplicates. Pinning `cudnn.deterministic` and seeding `DataLoader` workers made the Kaggle pipeline behave consistently across runs instead of bouncing between ResNet50 and ResNet101 every time I hit Run All. On the app side, serializing Gradio events on a single queue kept rapid clicks and English/Arabic RTL switches from leaving stale scores on screen.

## License

Code is under the [MIT License](LICENSE). Bundled fonts (`Manrope` and `IBM Plex Sans Arabic`) use the SIL Open Font License (see `oral_app/assets/fonts/`). The Kaggle source dataset does not ship a clear open license, so the dataset, sample photos, and model weights are not covered by MIT.

Two thousand one hundred and fifteen duplicate tooth cousins were evicted before the split, and none of them filed a complaint.
