"""Training-only augmentation; identical deterministic evaluation/inference preprocessing."""

from torchvision import transforms

IMAGE_SIZE = 224
NORMALIZE = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def get_transforms():
    train = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )
    validation = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )
    return train, validation
