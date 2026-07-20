<div align="center">

# 🖼️ Image Captioning on COCO Dataset

### *Transformer-Based Image Captioning with InceptionV3 & Multi-Head Attention*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-2.x-red.svg)](https://keras.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [Dataset](#-dataset)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Project Structure](#-project-structure)
- [Acknowledgments](#-acknowledgments)

---

## 🎯 Overview

This project implements an **end-to-end image captioning system** using a **Transformer-based encoder-decoder architecture**. The model generates natural language descriptions for images by combining:

- 🖼️ **CNN Encoder** (InceptionV3) for visual feature extraction
- 🧠 **Transformer Encoder** with multi-head self-attention
- ✍️ **Transformer Decoder** with causal masking for caption generation

> **Dataset:** [Microsoft COCO 2017](https://cocodataset.org/)  
> **Framework:** TensorFlow / Keras

### Key Features

- ✅ **Transformer architecture** — no RNNs, pure attention-based
- ✅ **Pretrained CNN** — InceptionV3 for robust visual features
- ✅ **Image augmentation** — random flip, rotation, contrast
- ✅ **Custom training loop** — with loss and accuracy tracking
- ✅ **Inference pipeline** — generate captions for any image

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Input Image   │────▶│   InceptionV3    │────▶│  CNN Encoder    │
│   (299×299×3)   │     │   (Feature Ext.) │     │  (Reshape)      │
└─────────────────┘     └──────────────────┘     └────────┬────────┘
                                                          │
                                                          ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Output Caption │◀────│  Transformer     │◀────│  Transformer    │
│  (Natural Lang) │     │  Decoder         │     │  Encoder        │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### Model Components

| Component | Description | Details |
|-----------|-------------|---------|
| **CNN Encoder** | InceptionV3 backbone | Pretrained on ImageNet, extracts 2048-dim features |
| **Transformer Encoder** | Multi-head self-attention | 1 layer, 512 embed dim, processes visual features |
| **Transformer Decoder** | Cross-attention + self-attention | 8 heads, 512 embed dim, 512 units, generates text |
| **Embeddings** | Token + Position embeddings | 15,000 vocab size, 40 max sequence length |
| **Image Augmentation** | Data augmentation pipeline | Random flip, rotation (0.2), contrast (0.3) |

### Hyperparameters

| Parameter | Value |
|-----------|-------|
| Max Caption Length | 40 tokens |
| Vocabulary Size | 15,000 |
| Embedding Dimension | 512 |
| Units (FFN) | 512 |
| Batch Size | 64 |
| Buffer Size | 1,000 |
| Epochs | 5 |
| Image Size | 299×299 |
| Dataset Size | 70,000 samples |
| Train/Val Split | 80% / 20% |

---

## 📊 Dataset

### COCO 2017 Dataset

- **Source:** [Microsoft COCO](https://cocodataset.org/)
- **Type:** Large-scale object detection, segmentation, and captioning dataset
- **Annotations:** `captions_train2017.json`
- **Images:** `train2017/` folder

### Data Preprocessing

```python
# Text preprocessing pipeline
def preprocess(text):
    text = text.lower()                          # Lowercase
    text = re.sub(r'[^\w\s]', '', text)         # Remove punctuation
    text = re.sub('\s+', ' ', text)              # Normalize whitespace
    text = text.strip()                          # Trim
    text = '[start] ' + text + ' [end]'          # Add special tokens
    return text
```

### Caption Examples

| Special Token | Purpose |
|---------------|---------|
| `[start]` | Marks beginning of caption |
| `[end]` | Marks end of caption |
| `''` (empty) | Padding token (mask) |

---

## ⚙️ Installation

### Prerequisites

- Python 3.8 or higher
- TensorFlow 2.x
- COCO 2017 dataset (~20GB)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/image-captioning-coco.git
cd image-captioning-coco

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
tensorflow>=2.10.0
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0
Pillow>=9.0.0
tqdm>=4.64.0
requests>=2.28.0
```

### Dataset Setup

Download COCO 2017 dataset and place in the following structure:

```
coco2017/
├── annotations/
│   └── captions_train2017.json
└── train2017/
    └── *.jpg (118,287 images)
```

Update the `BASE_PATH` in the code:
```python
BASE_PATH = '../input/coco-2017-dataset/coco2017'  # Your path here
```

---

## 🚀 Usage

### 1. Training

```bash
python image_captioning_on_coco_dataset.py
```

The script will:
1. Load and preprocess COCO captions (70K samples)
2. Build the tokenizer (15K vocabulary)
3. Create train/validation datasets
4. Train the model for 5 epochs with early stopping
5. Save model weights to `model.h5`
6. Save vocabulary to `vocab_coco.file`

### 2. Generate Captions

```python
from image_captioning_on_coco_dataset import generate_caption

# Caption a local image
caption = generate_caption('path/to/image.jpg')
print(caption)

# Caption with noise augmentation
caption = generate_caption('path/to/image.jpg', add_noise=True)
print(caption)
```

### 3. Inference on URL Images

```python
import requests
from PIL import Image

img_url = "https://example.com/image.jpg"
im = Image.open(requests.get(img_url, stream=True).raw)
im.save('tmp.jpg')

caption = generate_caption('tmp.jpg')
print('Predicted Caption:', caption)
```

---

## 📈 Results

### Training Metrics

| Metric | Value |
|--------|-------|
| Training Loss | Decreases over epochs |
| Validation Loss | Monitored for early stopping |
| Accuracy | Token-level prediction accuracy |

### Sample Outputs

```
Input: [Random COCO Image]
Predicted Caption: "a group of people standing on a beach with umbrellas"

Input: [URL Image]
Predicted Caption: "a person riding a skateboard on a ramp"
```

### Model Files

| File | Description | Size |
|------|-------------|------|
| `model.h5` | Trained model weights | ~50MB |
| `vocab_coco.file` | Saved tokenizer vocabulary | ~150KB |

---

## 🧠 Technical Details

### Transformer Decoder — Causal Masking

The decoder uses **causal (look-ahead) masking** to prevent the model from attending to future tokens during training:

```python
def get_causal_attention_mask(self, inputs):
    # Creates a lower-triangular mask
    # Ensures position i can only attend to positions 0..i
    mask = tf.cast(i >= j, dtype="int32")
```

### Loss Function

- **Sparse Categorical Crossentropy** with masking
- Padded positions (token = 0) are masked out
- Loss averaged over non-masked positions only

### Custom Training Loop

The model overrides `train_step()` and `test_step()` for:
- Image augmentation during training
- Gradient computation and application
- Loss and accuracy tracking

---

## 📁 Project Structure

```
image-captioning-coco/
├── image_captioning_on_coco_dataset.py   # Main implementation
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── .gitignore                             # Git ignore rules
├── .gitattributes                         # GitHub language detection
├── model.h5                               # Saved model weights
├── vocab_coco.file                        # Saved tokenizer vocabulary
└── coco2017/                              # Dataset (not in repo)
    ├── annotations/
    └── train2017/
```

---

## 🎓 Acknowledgments

- **Dataset:** [Microsoft COCO Dataset](https://cocodataset.org/)
- **Architecture:** Inspired by "Attention Is All You Need" (Vaswani et al., 2017)
- **Framework:** [TensorFlow](https://tensorflow.org) & [Keras](https://keras.io)
- **Pretrained CNN:** [InceptionV3](https://arxiv.org/abs/1512.00567) (Szegedy et al., 2015)

---

<div align="center">

**⭐ Star this repo if you found it helpful!**

</div>
