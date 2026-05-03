<div align="center">

<h1>🔎 Comparing Two Images Reveals Differences</h1>
<h3>Multi-Method Image Difference Detection & Similarity Analysis</h3>

<p><em>A comprehensive image comparison system that combines classical computer vision (SSIM, MSE, AbsDiff), deep feature extraction (ResNet18), semantic classification (CLIP), and metric learning (Siamese Network) to detect, visualize, and describe differences between two images.</em></p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.13-green?logo=opencv" alt="OpenCV">
  <img src="https://img.shields.io/badge/SSIM-scikit--image-orange" alt="SSIM">
  <img src="https://img.shields.io/badge/CLIP-ViT--B/32-purple" alt="CLIP">
  <img src="https://img.shields.io/badge/Siamese-ResNet18-red" alt="Siamese">
  <img src="https://img.shields.io/badge/Platform-Google%20Colab-orange?logo=googlecolab" alt="Colab">
  <img src="https://img.shields.io/badge/GPU-Tesla%20T4-76b900?logo=nvidia" alt="GPU">
</p>

</div>

---

## 📖 Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Methods Comparison](#methods-comparison)
- [Method 1 — Classical Pixel-Level Comparison](#method-1--classical-pixel-level-comparison)
- [Method 2 — Deep Feature Similarity (ResNet18)](#method-2--deep-feature-similarity-resnet18)
- [Method 3 — Semantic Classification (CLIP)](#method-3--semantic-classification-clip)
- [Method 4 — Siamese Network (Metric Learning)](#method-4--siamese-network-metric-learning)
- [Dataset](#dataset)
- [Visualization Pipeline](#visualization-pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Insights](#key-insights)
- [References](#references)

---

## 🔍 Overview

This project implements a **multi-layered image comparison and difference detection system** that answers the question: *"How different are these two images, and where exactly do they differ?"*

The system uses four complementary approaches — from simple pixel-level arithmetic to deep semantic understanding — each revealing different aspects of image similarity:

| Method | What it measures | Output |
|---|---|---|
| **SSIM + MSE** | Structural & pixel similarity | Score, diff map, bounding boxes |
| **AbsDiff + Heatmap** | Raw pixel intensity difference | Heatmap visualization |
| **ResNet18 Features** | Deep visual feature similarity | Cosine similarity, Euclidean distance |
| **CLIP** | Semantic/conceptual similarity | Natural language labels |
| **Siamese Network** | Learned pairwise distance | Contrastive loss, L2 distance |

### ✨ Key Features

- 📐 **SSIM + MSE** — perceptual quality metrics with contour-based difference highlighting
- 🌡️ **JET Heatmap** — visual difference intensity map using OpenCV colormap
- 🧠 **ResNet18 deep features** — 512-dim embedding cosine similarity
- 📝 **CLIP zero-shot labeling** — semantic description of each image
- 🔁 **Siamese Network** — contrastive learning for pairwise similarity

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         TWO INPUT IMAGES                         │
│                    img1 (256×256)  img2 (256×256)                │
└───────────────────────────────┬──────────────────────────────────┘
                                │
           ┌────────────────────┼─────────────────────┐
           │                    │                     │
           ▼                    ▼                     ▼
  ┌─────────────────┐  ┌────────────────┐  ┌─────────────────────┐
  │  CLASSICAL CV   │  │  DEEP FEATURES │  │  SEMANTIC + METRIC  │
  │                 │  │                │  │                     │
  │ ├ MSE           │  │ ResNet18 (−FC) │  │ ├ CLIP ViT-B/32     │
  │ ├ SSIM + Diff   │  │ 512-dim embed  │  │ │  Zero-shot labels  │
  │ ├ AbsDiff       │  │ Cosine sim     │  │ │                   │
  │ ├ Contours      │  │ Euclidean dist │  │ └ Siamese Network   │
  │ └ JET Heatmap   │  │                │  │   ResNet18 backbone │
  └─────────────────┘  └────────────────┘  │   ContrastiveLoss   │
           │                    │           └─────────────────────┘
           │                    │                     │
           └────────────────────┴─────────────────────┘
                                │
                         UNIFIED REPORT
                ┌───────────────────────────────┐
                │  Similarity Score (SSIM)       │
                │  Pixel Error (MSE)             │
                │  Deep Similarity (Cosine)      │
                │  Semantic Labels (CLIP)        │
                │  Difference Bounding Boxes     │
                │  Heatmap Visualization         │
                └───────────────────────────────┘
```

---

## ⚖️ Methods Comparison

<table>
  <thead>
    <tr>
      <th>Method</th>
      <th>Approach</th>
      <th>Speed</th>
      <th>Sensitivity</th>
      <th>Best Use Case</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MSE</td>
      <td>Pixel arithmetic</td>
      <td>Fastest</td>
      <td>Pixel-level</td>
      <td>Identical vs. different images</td>
    </tr>
    <tr>
      <td>SSIM</td>
      <td>Structural similarity</td>
      <td>Fast</td>
      <td>Perceptual</td>
      <td>Quality assessment, tamper detection</td>
    </tr>
    <tr>
      <td>AbsDiff + Heatmap</td>
      <td>Absolute difference</td>
      <td>Fastest</td>
      <td>Pixel-level</td>
      <td>Visualizing where differences occur</td>
    </tr>
    <tr>
      <td>ResNet18 Features</td>
      <td>Deep embeddings</td>
      <td>Medium</td>
      <td>Semantic</td>
      <td>Perceptually similar images</td>
    </tr>
    <tr>
      <td>CLIP</td>
      <td>Vision-language</td>
      <td>Medium</td>
      <td>Semantic</td>
      <td>Describing <em>what</em> is different</td>
    </tr>
    <tr>
      <td>Siamese Network</td>
      <td>Metric learning</td>
      <td>Medium</td>
      <td>Task-specific</td>
      <td>Custom similarity with few samples</td>
    </tr>
  </tbody>
</table>

---

## 📐 Method 1 — Classical Pixel-Level Comparison

### 1a. SSIM + MSE

```python
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

def compare_images(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Mean Squared Error — lower = more similar
    mse = np.mean((gray1 - gray2) ** 2)

    # SSIM — higher = more similar (range: -1 to 1)
    score, diff = ssim(gray1, gray2, full=True)
    diff = (diff * 255).astype("uint8")   # Pixel-level difference map

    return mse, score, diff
```

**SSIM (Structural Similarity Index)** compares images across three components:
- **Luminance** — average pixel intensity
- **Contrast** — standard deviation of pixel intensities
- **Structure** — normalized cross-correlation of local patches

**MSE (Mean Squared Error)** is the simplest global dissimilarity measure — the average squared pixel intensity difference. Unlike SSIM, it has no perception model, so small perceptual differences can produce large MSE values.

| Metric | Range | Interpretation |
|---|---|---|
| MSE | [0, ∞) | 0 = identical; higher = more different |
| SSIM | [-1, 1] | 1.0 = identical; values near 0 or negative = very different |

### 1b. Difference Region Highlighting

```python
def highlight_differences(img1, img2):
    mse, score, diff = compare_images(img1, img2)

    # Otsu thresholding to isolate significant difference regions
    thresh = cv2.threshold(
        diff, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )[1]

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    img1_copy = img1.copy()
    img2_copy = img2.copy()

    for c in contours:
        if cv2.contourArea(c) > 100:       # Filter out tiny noise regions
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(img1_copy, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.rectangle(img2_copy, (x, y), (x+w, y+h), (0, 0, 255), 2)

    return mse, score, img1_copy, img2_copy, diff
```

The difference regions are highlighted with **red bounding boxes** on both images, making it immediately clear where the changes occurred.

### 1c. Improved Contour Detection with Morphology

```python
def improved_contour(img1, img2):
    _, _, diff = compare_images(img1, img2)

    # Blur to reduce noise before thresholding
    blur = cv2.GaussianBlur(diff, (5, 5), 0)

    # Otsu threshold on blurred diff
    thresh = cv2.threshold(
        blur, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]

    # Morphological closing to fill small holes in contour regions
    kernel = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    output = img1.copy()
    for c in contours:
        if cv2.contourArea(c) > 200:       # Stricter area filter
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 2)

    return output
```

This improved version adds Gaussian blur before thresholding and morphological closing to merge nearby difference regions into cohesive bounding boxes, reducing fragmentation from noise.

### 1d. Absolute Difference Heatmap

```python
def absdiff_method(img1, img2):
    diff = cv2.absdiff(img1, img2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    return gray

def show_heatmap(diff):
    # Apply JET colormap: blue=small diff, red=large diff
    heatmap = cv2.applyColorMap(diff, cv2.COLORMAP_JET)
    plt.imshow(cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB))
    plt.title("Difference Heatmap")
    plt.axis('off')
    plt.show()
```

The **JET colormap** encodes difference intensity visually: blue regions are nearly identical, while red/yellow regions have the largest pixel differences. This gives an intuitive spatial distribution of where the images diverge.

### SSIM Interpretation Scale

```python
def describe_difference(mse, ssim_score):
    if ssim_score > 0.9:
        return "Images are nearly identical"
    elif ssim_score > 0.7:
        return "Images are quite similar with minor differences"
    elif ssim_score > 0.4:
        return "Images have significant differences"
    else:
        return "Images are completely different"
```

---

## 🧠 Method 2 — Deep Feature Similarity (ResNet18)

```python
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from scipy.spatial.distance import euclidean

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load ResNet18, remove final classification layer
model = models.resnet18(weights="IMAGENET1K_V1")
model = torch.nn.Sequential(*list(model.children())[:-1])
model = model.to(device).eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

def extract_features(img):
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feat = model(x).squeeze().cpu().numpy()
    return feat

feat1 = extract_features(img1)   # shape: (512,)
feat2 = extract_features(img2)

# Cosine similarity
cos_sim = cosine_similarity([feat1], [feat2])[0][0]
print(f"Deep Feature Similarity: {cos_sim:.5f}")   # 0.68494

# Normalized Euclidean distance
feat1_n = normalize([feat1])[0]
feat2_n = normalize([feat2])[0]
distance = euclidean(feat1_n, feat2_n)
print(f"Normalized Distance: {distance:.5f}")       # 0.79381
```

### Results

| Metric | Value | Interpretation |
|---|---|---|
| Cosine Similarity | **0.68494** | Moderate feature overlap — same domain, different content |
| Normalized Euclidean Distance | **0.79381** | Moderate distance in feature space |

Unlike pixel-level methods, ResNet18 features capture semantic content — two images of cats will be more similar than a cat and a landscape, even if their pixel distributions are completely different.

---

## 📝 Method 3 — Semantic Classification (CLIP)

```python
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

model_clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Define candidate semantic labels
labels = [
    "a photo of a cat",
    "a photo of a dog",
    "a white cat",
    "a black cat",
    "a cute animal",
    "an outdoor scene"
]

def classify_clip(img_pil, labels):
    inputs = processor(
        text=labels, images=img_pil,
        return_tensors="pt", padding=True
    )

    pixel_values    = inputs["pixel_values"].to(device)
    input_ids       = inputs["input_ids"].to(device)
    attention_mask  = inputs["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model_clip(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    probs = outputs.logits_per_image.softmax(dim=1)
    idx   = probs.argmax().item()
    return labels[idx], probs[0][idx].item()

# Run classification
label1, conf1 = classify_clip(img1_pil, labels)
label2, conf2 = classify_clip(img2_pil, labels)

print(f"Image 1: {label1} | confidence: {conf1:.4f}")
print(f"Image 2: {label2} | confidence: {conf2:.4f}")

# Describe difference in natural language
def describe_images(label1, label2):
    if label1 == label2:
        return f"Both images show: {label1}"
    else:
        return f"Image 1: {label1}, Image 2: {label2}"
```

CLIP enables **zero-shot semantic description** of image differences. While pixel metrics tell you *how much* images differ, CLIP tells you *what* they contain — enabling natural language descriptions like "Image 1 shows a white cat; Image 2 shows a black cat."

---

## 🔁 Method 4 — Siamese Network (Metric Learning)

### Architecture

```python
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights="IMAGENET1K_V1")
        self.base = nn.Sequential(*list(base.children())[:-1])

    def forward_once(self, x):
        feat = self.base(x).view(x.size(0), -1)
        feat = F.normalize(feat, p=2, dim=1)   # L2 normalize
        return feat

    def forward(self, x1, x2):
        f1 = self.forward_once(x1)
        f2 = self.forward_once(x2)
        return f1, f2
```

### Contrastive Loss

```python
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=2.0):
        super().__init__()
        self.margin = margin

    def forward(self, f1, f2, label):
        dist = F.pairwise_distance(f1, f2)
        loss = torch.mean(
            label       * torch.pow(dist, 2) +          # Same → push together
            (1 - label) * torch.pow(
                torch.clamp(self.margin - dist, min=0), 2
            )                                            # Different → push apart
        )
        return loss
```

**Contrastive Loss** trains the network with two objectives simultaneously:
- **Positive pairs** (label=1, same class): minimize distance between embeddings
- **Negative pairs** (label=0, different class): push embeddings apart by at least `margin`

### Training Steps

```python
optimizer = torch.optim.Adam(model_siamese.parameters(), lr=1e-4)
criterion = ContrastiveLoss(margin=2.0)

def train_step(img1, img2, same=True):
    model_siamese.train()

    x1 = transform(img1).unsqueeze(0).to(device)
    x2 = transform(img2).unsqueeze(0).to(device)
    label = torch.tensor([1.0 if same else 0.0]).to(device)

    f1, f2 = model_siamese(x1, x2)
    loss   = criterion(f1, f2, label)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return loss.item()

# Training demonstration
print("Before training distance:", check_distance(img1, img2))   # 0.7938

loss_pos = train_step(img1, img1, same=True)    # Positive pair
loss_neg = train_step(img1, img2, same=False)   # Negative pair

print("Loss (positive pair):", loss_pos)    # ~0.0 (already close)
print("Loss (negative pair):", loss_neg)    # 3.77 (being pushed apart)
print("After training distance:", check_distance(img1, img2))    # 0.8201
```

### Training Results

| Step | Metric | Value |
|---|---|---|
| Before training | Pairwise distance | 0.7938 |
| Positive pair loss | Contrastive loss | ~5.1e-10 (near zero) |
| Negative pair loss | Contrastive loss | **3.7678** |
| After training | Pairwise distance | 0.8201 (increased — pushing apart) |

The negative pair loss of 3.77 shows the network is actively learning to push the two different images further apart in embedding space.

---

## 📦 Dataset

**Cat and Dog Dataset** from Kaggle (`tongpython/cat-and-dog`).

| Property | Value |
|---|---|
| Source | Kaggle: `tongpython/cat-and-dog` |
| Content | Cats and dogs images |
| Used subset | `training_set/training_set/cats/` |
| Image size | Resized to 256×256 for all methods |

```python
import os, random, cv2

def load_image(path, size=(256, 256)):
    img = cv2.imread(path)
    img = cv2.resize(img, size)
    return img

def get_random_images(folder):
    files  = os.listdir(folder)
    img1   = random.choice(files)
    img2   = random.choice(files)
    return folder + "/" + img1, folder + "/" + img2

# Download
# !kaggle datasets download -d tongpython/cat-and-dog
# !unzip cat-and-dog.zip

img_path1, img_path2 = get_random_images("training_set/training_set/cats")
img1 = load_image(img_path1)
img2 = load_image(img_path2)
```

> **Note on the test pair:** The two randomly sampled cat images produced MSE=106.58 and SSIM=0.14, confirming they are completely different images despite being from the same category (cats). This is expected — different cats photographed in different environments will have very low pixel-level similarity.

---

## 🎨 Visualization Pipeline

The full visualization displays all comparison outputs side by side:

```python
import matplotlib.pyplot as plt

def show_full_comparison(img1, img2, out1, out2, diff, heatmap):
    plt.figure(figsize=(15, 10))

    plots = [
        (img1, "Image 1 (Original)"),
        (img2, "Image 2 (Original)"),
        (out1, "Image 1 + Differences"),
        (out2, "Image 2 + Differences"),
        (diff, "SSIM Difference Map"),
        (heatmap, "JET Heatmap"),
    ]

    for i, (img, title) in enumerate(plots):
        plt.subplot(2, 3, i + 1)
        plt.title(title)
        if len(img.shape) == 2:
            plt.imshow(img, cmap='gray')
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')

    plt.tight_layout()
    plt.show()
```

---

## ⚙️ Installation

### Requirements

- Python 3.12
- GPU with CUDA (optional but recommended for CLIP and Siamese)
- Kaggle API credentials for dataset download

### Install Dependencies

```bash
pip install opencv-python scikit-image matplotlib tqdm
pip install torch torchvision
pip install transformers
pip install scikit-learn scipy
```

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | 4.13.x | Image I/O, preprocessing, contour detection |
| `scikit-image` | 0.25.x | SSIM computation |
| `matplotlib` | 3.10.x | Visualization |
| `torch` + `torchvision` | 2.10.x | ResNet18, Siamese Network |
| `transformers` | 5.0.x | CLIP model and processor |
| `scikit-learn` | — | Cosine similarity, normalization |
| `scipy` | — | Euclidean distance |

---

## 🚀 Usage

### Full Pipeline (All Methods)

```python
# Step 1: Load two images
img1 = load_image("path/to/image1.jpg")
img2 = load_image("path/to/image2.jpg")

# Step 2: Classical comparison
mse, score, out1, out2, diff = highlight_differences(img1, img2)
print(f"MSE: {mse:.2f} | SSIM: {score:.4f}")
print(describe_difference(mse, score))

# Step 3: Heatmap
diff_abs = absdiff_method(img1, img2)
show_heatmap(diff)

# Step 4: Improved contour detection
out_improved = improved_contour(img1, img2)

# Step 5: ResNet18 deep features
feat1 = extract_features(img1)
feat2 = extract_features(img2)
cos_sim  = cosine_similarity([feat1], [feat2])[0][0]
distance = euclidean(normalize([feat1])[0], normalize([feat2])[0])
print(f"Cosine Sim: {cos_sim:.5f} | Distance: {distance:.5f}")

# Step 6: CLIP semantic labels
img1_pil = cv2_to_pil(img1)
img2_pil = cv2_to_pil(img2)
label1, conf1 = classify_clip(img1_pil, labels)
label2, conf2 = classify_clip(img2_pil, labels)
print(describe_images(label1, label2))

# Step 7: Siamese Network training
loss_pos = train_step(img1, img1, same=True)
loss_neg = train_step(img1, img2, same=False)
dist = check_distance(img1, img2)
print(f"Siamese Distance: {dist:.5f}")
```

---

## 📁 Project Structure

```
image-difference-detection/
│
├── 📓 comparing_two_images_reveals_differences.ipynb   # Main notebook
├── 📄 README.md                                         # This file
│
└── 📁 training_set/                                     # Cat-and-Dog dataset
    └── training_set/
        ├── cats/    (~4,000 cat images)
        └── dogs/    (~4,000 dog images)
```

---

## 💡 Key Insights

### ✅ No Single Method is Universally Best

Each method captures a different aspect of image similarity. MSE/SSIM excel at detecting pixel-level tampering. ResNet18 features detect semantic content similarity even when pixel distributions are completely different. CLIP goes a step further by describing the content in natural language. Siamese networks are ideal when you have specific similarity criteria to learn from examples.

### 📉 SSIM = 0.14 Means "Completely Different" — As Expected

Two randomly sampled photos of different cats will naturally have very low SSIM because SSIM is a local structural similarity measure. A white cat in a living room and a tabby cat outdoors will have different luminance patterns, textures, and structures — even though they are both cats. This demonstrates why semantic methods (ResNet, CLIP) are necessary for concept-level comparison.

### 🌡️ JET Heatmaps Provide Spatial Intuition

The absolute difference heatmap encoded with the JET colormap gives an immediate visual sense of where images diverge spatially — hot (red/yellow) regions indicate the most changed areas. This is particularly useful for tamper detection, document comparison, and before/after change analysis.

### 🔁 Contrastive Loss Pushes Different Images Apart

The Siamese network's contrastive loss of 3.77 for the negative pair (different cat images) versus ~0.0 for the positive pair (same image) shows the network is correctly learning to create a discriminative metric space. The distance increasing from 0.7938 to 0.8201 after just one negative training step demonstrates the gradient direction is correct.

### 🎯 Morphological Operations Reduce Noise in Contour Detection

The improved contour detection with Gaussian blur and morphological closing produces cleaner, more coherent bounding boxes compared to the naive Otsu thresholding approach. Without morphological closing, small noise regions create many tiny, scattered boxes that obscure the actual differences.

### ⚠️ Practical Application Notes

Pixel-level methods (MSE, SSIM, AbsDiff) require both images to be aligned and at the same scale. They are ideal for document comparison, image authentication, or before/after analysis where the scene geometry is fixed. For comparing semantically similar but visually different images (e.g., the same subject in different lighting), deep feature methods are more appropriate. CLIP provides the most human-interpretable output but requires GPU for reasonable speed.

---

## 📚 References

- [SSIM: Image Quality Assessment](https://ieeexplore.ieee.org/document/1284395) — Wang et al. (2004)
- [OpenCV Documentation](https://docs.opencv.org/)
- [scikit-image SSIM](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity)
- [ResNet: Deep Residual Learning](https://arxiv.org/abs/1512.03385) — He et al. (2016)
- [CLIP: Learning Transferable Visual Models](https://arxiv.org/abs/2103.00020) — Radford et al. (2021)
- [Siamese Neural Networks for One-Shot Image Recognition](https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf) — Koch et al. (2015)
- [Dimensionality Reduction by Learning an Invariant Mapping](http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf) — Hadsell et al. (2006) — Contrastive Loss paper

---

<div align="center">

<p>Built with ❤️ using <strong>OpenCV</strong> · <strong>scikit-image</strong> · <strong>ResNet18</strong> · <strong>CLIP</strong> · <strong>PyTorch</strong> · <strong>Google Colab</strong></p>

</div>