import os
import cv2
import torch
from collections import Counter
from torch.utils.data import Dataset
import numpy as np

DEFECT_NAMES = [
    'Open Circuit',
    'Short Circuit',
    'Mouse Bite',
    'Spur',
    'Copper Protrusion',
    'Pin Hole',
    'No Defect'
]

class PCBDefectDataset(Dataset):
    def __init__(self, data_dir, split_file, transform=None, oversample=False):
        self.data_dir  = data_dir
        self.transform = transform
        self.samples   = []

        with open(split_file, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()

            # Defective test image
            img_name   = parts[0].replace('/', os.sep).replace('.jpg', '_test.jpg')
            img_path   = os.path.join(data_dir, img_name)
            label_path = os.path.join(data_dir, parts[1].replace('/', os.sep))
            label      = self._get_label(label_path)
            if label is not None:
                self.samples.append((img_path, label))

            # Template image → No Defect (class 6)
            temp_name = parts[0].replace('/', os.sep).replace('.jpg', '_temp.jpg')
            temp_path = os.path.join(data_dir, temp_name)
            if os.path.exists(temp_path):
                self.samples.append((temp_path, 6))

        print(f"Loaded {len(self.samples)} samples")

        counts = Counter([s[1] for s in self.samples])
        print("Class distribution:")
        for i in range(7):
            print(f"  Class {i} ({DEFECT_NAMES[i]:20s}): {counts.get(i, 0)} samples")

        if oversample:
            self.samples = self._oversample()
            print(f"\nAfter oversampling: {len(self.samples)} samples")
            counts = Counter([s[1] for s in self.samples])
            for i in range(7):
                print(f"  Class {i} ({DEFECT_NAMES[i]:20s}): {counts.get(i, 0)} samples")

    def _oversample(self):
        counts    = Counter([s[1] for s in self.samples])
        max_count = max(counts.values())

        oversampled = []
        for label in range(7):
            class_samples = [s for s in self.samples if s[1] == label]
            if len(class_samples) == 0:
                continue
            multiplier   = max_count // len(class_samples)
            remainder    = max_count  % len(class_samples)
            oversampled += class_samples * multiplier
            oversampled += class_samples[:remainder]

        return oversampled

    def _get_label(self, label_path):
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            if len(lines) == 0:
                return None
            parts = lines[0].strip().split()
            return int(parts[4]) - 1
        except:
            return None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]

        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))

        if self.transform:
            img = self.transform(img)

        return img, label