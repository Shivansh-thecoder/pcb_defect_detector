# PCB Defect Detector

A computer vision system that detects and classifies manufacturing defects in PCB (Printed Circuit Board) images using a **CNN built from scratch** in PyTorch, with a live Gradio web interface for real-time inference.

---

## Demo

Upload any PCB image and get instant defect classification:

```
🔴 Open Circuit     — Confidence: 98.9%
🟠 Short Circuit    — Confidence: 87.3%
🟡 Mouse Bite       — Confidence: 91.2%
✅ No Defect        — Confidence: 94.1%
```

---

## What It Does

PCB manufacturing requires every board to be inspected for defects before shipping. Manual inspection is slow and error-prone. This project automates defect detection using deep learning.

```
Input: PCB image
         ↓
   CNN (3 Conv layers)
         ↓
Output: Defect type + confidence score
```

---

## Defect Classes

| Class | Defect | Description |
|-------|--------|-------------|
| 0 | Open Circuit | Break in copper trace |
| 1 | Short Circuit | Unintended connection between traces |
| 2 | Mouse Bite | Missing copper on board edge |
| 3 | Spur | Extra copper protrusion |
| 4 | Copper Protrusion | Excess copper on trace |
| 5 | Pin Hole | Small hole in copper trace |
| 6 | No Defect | Perfect PCB — no issues found |

---

## Project Structure

```
pcb_defect_detector/
│
├── data/
│   └── PCBData/          ← DeepPCB dataset
│
├── src/
│   ├── dataset.py        ← Custom PyTorch Dataset with oversampling
│   ├── transforms.py     ← Image augmentation pipeline
│   ├── model.py          ← CNN architecture (from scratch)
│   ├── train.py          ← Training loop with weighted loss + scheduler
│   └── evaluate.py       ← Metrics, per-class accuracy, confusion matrix
│
├── results/
│   ├── best_model.pth    ← Saved model weights
│   └── confusion_matrix.png
│
├── app.py                ← Gradio web interface
├── main.py               ← Entry point (train / eval modes)
└── README.md
```

---

## CNN Architecture

```
Input (3 × 224 × 224)
        ↓
Conv2d(3→32)  + ReLU + MaxPool  →  32 × 112 × 112
        ↓
Conv2d(32→64) + ReLU + MaxPool  →  64 × 56 × 56
        ↓
Conv2d(64→128)+ ReLU + MaxPool  → 128 × 28 × 28
        ↓
Flatten → 100,352
        ↓
Linear(100352→256) + ReLU + Dropout(0.5)
        ↓
Linear(256→7)
        ↓
Output: 7 class scores
```

Total parameters: **25,785,158**

---

## Key ML Challenges Solved

**1. Severe Class Imbalance**
```
Original distribution:
  Open Circuit:  838 samples (83% of data!)
  Pin Hole:        6 samples (0.6%)

Fix: Oversampling — repeated rare classes to 1000 samples each
     with different augmentations every pass
```

**2. Model Always Predicting Majority Class**
```
Problem: Without fix, model predicted Open Circuit 100% of the time
         achieving 94% accuracy by ignoring rare classes

Fix: Weighted CrossEntropyLoss — rare class mistakes penalized more
```

**3. No "Normal" Class**
```
Problem: Model trained only on defective images
         → always predicted a defect, even for perfect PCBs

Fix: Added _temp.jpg images as Class 6 (No Defect)
     → model now correctly identifies defect-free boards
```

---

## Training Details

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.0003 with ReduceLROnPlateau |
| Batch Size | 32 |
| Epochs | 40 |
| GPU | NVIDIA RTX 4060 Laptop |
| Augmentation | Flip, Rotate, ColorJitter, Affine |

---

## How to Run

**Install dependencies:**
```bash
pip install torch torchvision opencv-python gradio scikit-learn seaborn matplotlib
```

**Train:**
```bash
python main.py train
```

**Evaluate:**
```bash
python main.py eval
```

**Launch Gradio demo:**
```bash
python app.py
```
Then open `http://localhost:7860` in your browser.

---

## Dataset

[DeepPCB Dataset](https://github.com/tangsanli5201/DeepPCB) — 1000 training pairs, 500 test pairs, 6 defect types.

---

## Skills Demonstrated

- CNN architecture design from scratch in PyTorch
- Custom Dataset and DataLoader implementation
- Class imbalance handling (oversampling + weighted loss)
- Learning rate scheduling
- GPU training with CUDA
- Gradio web app deployment
- Confusion matrix and per-class evaluation metrics

---

## Author

**Shivansh** — ECE + ML/AI enthusiast building at the intersection of hardware and intelligence.

[GitHub](https://github.com/Shivansh-thecoder)