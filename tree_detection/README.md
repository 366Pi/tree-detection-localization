# Tree Detection and Localization — YOLOv8

A computer vision solution for detecting and localizing trees in images, built as a contribution to the **FloCard Tree Detection and Localization Challenge**. This project uses a fine-tuned YOLOv8 object detection model to identify whether one or more trees are present in a submitted image and provides bounding box coordinates for each detected tree.

---

## Background

[FloCard](https://flocard.io) is a sustainability-focused digital platform supporting afforestation projects through its Tree Planters App. The app allows communities, planters, and farms to digitally tag and trace trees using geo-tagged images and map-based boundary tools, often in remote or low-connectivity areas.

During tree tagging, users may accidentally capture non-tree images, unclear images, partial tree images, or images where multiple trees and background objects are mixed together. If such an image passes through the approval process, it can become an incorrect blockchain-based tree asset — affecting carbon and GHG offset estimates downstream.

This project provides an AI-assisted detection layer that checks whether a captured image contains a valid tree before it enters the approval pipeline.

---

## Approach

### Why YOLOv8?

This solution uses **YOLOv8n** (nano variant) fine-tuned on a custom tree dataset. YOLO (You Only Look Once) was chosen because:

- It is a single-pass real-time detector — fast enough for mobile-adjacent workflows
- It produces bounding boxes directly, matching the challenge's localization requirement
- The nano variant is lightweight (6.2 MB) — suitable for edge deployment or low-resource environments
- It supports confidence scores per detection, enabling low-confidence flagging
- It has strong community support, active maintenance, and excellent documentation

### Pipeline

```
Input image
     ↓
YOLOv8n inference (conf threshold = 0.25)
     ↓
     ├── One or more detections → bounding boxes + confidence scores
     └── No detection → flagged as no-tree or low-confidence image
     ↓
Output: annotated image + detection metadata
```

---

## Project Structure

```
tree_detection/
    ├── dataset/
    │     ├── images/
    │     │     ├── train/
    │     │     └── val/
    │     └── labels/
    │           ├── train/
    │           └── val/
    ├── weights/
    │     └── best.pt
    ├── test_images/
    ├── runs/
    ├── data.yaml
    ├── train.py
    └── predict.py

```

The `runs/` folder is created automatically by YOLO when training or prediction is run. It contains training curves, metrics, confusion matrices, and saved weights per run.

---

## Requirements

- Python 3.10+
- ultralytics
- torch
- torchvision
- Pillow

Install all dependencies:

```bash
pip install ultralytics torch torchvision Pillow
```

For GPU training (recommended):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## Dataset

### Label Format

Labels are in YOLO format. Each image has a corresponding `.txt` file where each line represents one detected object:

```
class_id center_x center_y width height
```

All values are normalized between 0 and 1 relative to image dimensions. Class `0` = `trees`.

### data.yaml

```yaml
train: dataset/images/train
val: dataset/images/val

nc: 1
names: ['trees']
```

### Dataset Stats

| Split | Images | Labels |
|-------|--------|--------|
| Train | 415 | 383 |
| Val | 139 | 119 |
| Total | 554 | 502 |

Background images (images with no trees) are included intentionally — they teach the model to avoid false positives on backgrounds, roads, and non-tree vegetation.

### Data Sources

- Manually captured and annotated tree images from field sessions
- Open-license tree images sourced from public datasets and annotated manually

### Annotation Process

All images were annotated manually using bounding boxes in YOLO format. Each annotation marks the visible extent of a tree including the trunk and canopy. Images where the tree is heavily occluded, too small, or ambiguous were excluded from the dataset to maintain label quality.

---

## Training

### Local Training

```bash
python train.py
```

Note: CPU training is very slow (~45 min per epoch). GPU is strongly recommended.

### Training on Google Colab (recommended)

Google Colab provides free T4 GPU access (~1–2 min per epoch).

**Step 1 — Zip your dataset:**

```powershell
Compress-Archive -Path "dataset", "data.yaml" -DestinationPath "sapling_clean.zip"
```

**Step 2 — Upload to Google Drive.**

**Step 3 — Open [colab.research.google.com](https://colab.research.google.com), set runtime to T4 GPU.**

**Step 4 — Run these cells:**

```python
# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Extract dataset
import zipfile, os, shutil
with zipfile.ZipFile('/content/drive/MyDrive/sapling_clean.zip', 'r') as z:
    z.extractall('/content/')

# Fix Windows-style paths if needed
os.makedirs('/content/dataset/images/train', exist_ok=True)
os.makedirs('/content/dataset/images/val', exist_ok=True)
os.makedirs('/content/dataset/labels/train', exist_ok=True)
os.makedirs('/content/dataset/labels/val', exist_ok=True)
for f in os.listdir('/content/'):
    if '\\' in f:
        old = os.path.join('/content/', f)
        new = os.path.join('/content/', f.replace('\\', '/'))
        os.makedirs(os.path.dirname(new), exist_ok=True)
        shutil.move(old, new)

# Install
!pip install ultralytics -q

# Verify GPU
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# Train
from ultralytics import YOLO
model = YOLO("yolov8n.pt")
model.train(
    data="/content/data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    patience=40,
    name="sapling_v1",
    hsv_h=0.01,
    hsv_s=0.4,
    hsv_v=0.2,
    degrees=5,
    translate=0.05,
    scale=0.2,
    fliplr=0.5,
    mosaic=0.1,
    mixup=0.0,
    cache=False,
    save=True,
    save_period=10,
    val=True,
    plots=True,
)

# Save results to Drive
shutil.copytree(
    "/content/runs/detect/sapling_v1",
    "/content/drive/MyDrive/sapling_v1_results/final",
    dirs_exist_ok=True
)
print("Saved!")
```

**Step 5 — Download `best.pt` from Google Drive and save to `weights/best.pt`.**

### Training Configuration

| Parameter | Value | Reason |
|-----------|-------|--------|
| Model | YOLOv8n | Lightweight, fast, good for small datasets |
| Epochs | 100 | With early stopping at patience=40 |
| Image size | 640 | Standard YOLO input size |
| Batch size | 8 | Stable on small datasets |
| Patience | 40 | Stops early if no mAP50 improvement |
| Optimizer | AdamW (auto) | Better convergence than SGD on small data |
| HSV augmentation | h=0.01, s=0.4, v=0.2 | Handles lighting variation in field images |
| Flip LR | 0.5 | Trees appear in all orientations |
| Mosaic | 0.1 | Light mosaic to avoid over-augmentation |

---

## Prediction

### Running predictions

```bash
python predict.py
```

By default, runs on all images in `test_images/`. Edit `predict.py` to change the source path to a single image or a different folder.

Output images with bounding boxes drawn are saved to `runs/detect/predictions/` and opened automatically in the default image viewer.

### Example terminal output

```
Image: field_capture_001.jpg
Trees detected: 2
  Tree 1: confidence=0.82 | box=[120, 45, 380, 290]
  Tree 2: confidence=0.61 | box=[400, 60, 610, 310]

Image: road_photo.jpg
Trees detected: 0
  No trees detected!
```

### Confidence threshold

The default confidence threshold is `0.25`. Lower this to detect more trees at the risk of more false positives. Raise it to reduce false positives at the risk of missing some trees.

```python
# In predict.py
results = model.predict(source=SOURCE, conf=0.25)
```

### Detection metadata

Each detection returns:

| Field | Description |
|-------|-------------|
| `conf` | Confidence score (0–1) |
| `xyxy` | Bounding box in pixel coordinates [x1, y1, x2, y2] |
| `xywhn` | Bounding box normalized [cx, cy, w, h] |
| `cls` | Class ID (0 = trees) |

---

## Model Performance

Best model: `weights/best.pt`

| Metric | Value |
|--------|-------|
| Precision | 0.637 |
| Recall | 0.463 |
| mAP50 | 0.558 |
| mAP50-95 | 0.292 |
| Model size | 6.2 MB |
| Inference speed (CPU) | ~63ms per image |
| Inference speed (T4 GPU) | ~7ms per image |

### Training run history

| Run | Model | Precision | Recall | mAP50 | Dataset size | Notes |
|-----|-------|-----------|--------|-------|-------------|-------|
| sapling_detector-2 | YOLOv8n | **0.637** | **0.463** | **0.558** | ~400 clean images | Current best |
| sapling_detector_v3-2 | YOLOv8s | 0.461 | 0.476 | 0.491 | ~400 mixed images | Larger model |
| sapling_v1 | YOLOv8n | 0.484 | 0.335 | 0.374 | ~550 mixed images | Mixed quality dataset |

---

## Assumptions

- A "tree" or "sapling" is defined as any visible woody plant at any growth stage —
  including newly planted seedlings, young saplings, and fully grown mature trees
- Both terms "tree" and "sapling" refer to the same detection class (`trees`) in this model
- A sapling is considered detectable if it has a visible stem and at least partial
  above-ground structure — very small seedlings below ~10cm may not be detectable
- Images may contain one or multiple trees or saplings
- Background-only images (no trees or saplings) are valid inputs and should return
  zero detections
- Confidence threshold of 0.25 is used to prioritize recall over precision at
  inference time — the model errs on the side of flagging possible trees or saplings
  rather than missing them
- Images are assumed to be captured in daylight or reasonable lighting conditions
- Images are assumed to be ground-level captures as typically taken during field
  tree tagging sessions

---

## Limitations and Failure Cases

| Scenario | Behavior |
|----------|----------|
| Very small or distant saplings | May be missed — model trained mostly on mid-range shots |
| Dense forest canopy | May detect as one large box instead of individual trees |
| Night or very dark images | Low confidence or missed detections |
| Heavily occluded trees | Partial detections or missed |
| Non-tree plants (shrubs, grass) | Occasional false positives |
| Images with no trees | Generally returns zero detections correctly |
| Low-resolution or blurry images | Reduced confidence scores |
| Unusual camera angles (overhead drone) | Reduced accuracy — training data is mostly ground-level |

---

## Improving the Model

To push precision and recall beyond current levels:

1. **Add more manually labeled images** — model performance scales directly with data quality and quantity
2. **Add more diverse images** — different lighting, seasons, tree species, and camera angles
3. **Add more background images** — reduces false positives on non-tree scenes
4. **Upgrade to YOLOv8s or YOLOv8m** — larger models once dataset reaches 500+ clean images

Expected performance at different dataset sizes:

| Training images | Expected precision | Expected recall |
|----------------|-------------------|-----------------|
| ~400 | 0.63–0.68 | 0.46–0.52 |
| ~600 | 0.68–0.73 | 0.55–0.62 |
| ~1000+ | 0.75+ | 0.65+ |

---

## Data Guidelines

- Do not commit private geo-tagged images, precise location data, private farm or project data, credentials, or restricted-license imagery
- Use only open-license, contributor-created, or maintainer-approved images
- Contact [abhijeet@366pitech.com](mailto:abhijeet@366pitech.com) to request access to sample image packs

---

## Contributing

1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Include setup and running instructions
5. Include sample output using safe, open, synthetic, or approved images
6. Document assumptions and known limitations
7. Submit a pull request

---

## Contact

For image sample access or questions about the challenge:
[abhijeet@366pitech.com](mailto:abhijeet@366pitech.com)
