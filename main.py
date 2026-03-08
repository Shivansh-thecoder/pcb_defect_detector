import sys
from src.dataset import PCBDefectDataset
from src.transforms import get_transforms
from src.model import PCBDefectCNN
from src.train import train_model
from src.evaluate import evaluate_model

train_transform, val_transform = get_transforms()

train_dataset = PCBDefectDataset(
    data_dir   = r"C:\Projects\pcb defect detector\data",
    split_file = r"C:\Projects\pcb defect detector\data\trainval.txt",
    transform  = train_transform,
    oversample = True
)

test_dataset = PCBDefectDataset(
    data_dir   = r"C:\Projects\pcb defect detector\data",
    split_file = r"C:\Projects\pcb defect detector\data\test.txt",
    transform  = val_transform,
    oversample = False
)

model = PCBDefectCNN(num_classes=7)

mode = sys.argv[1] if len(sys.argv) > 1 else 'train'

if mode == 'train':
    print("=== Training Mode ===")
    model = train_model(model, train_dataset, epochs=40, batch_size=32, lr=0.0003)

elif mode == 'eval':
    print("=== Evaluation Mode ===")
    evaluate_model(model, test_dataset)

else:
    print(f"Unknown mode: {mode}")
    print("Usage: uv run main.py [train|eval|app]")