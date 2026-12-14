from pathlib import Path

from torchvision.datasets import MNIST

data_dir = Path(__file__).resolve().parents[1] / "data" / "raw"

train_dataset = MNIST(
    root=data_dir,
    train=True,
    download=True,
)
test_dataset = MNIST(
    root=data_dir,
    train=False,
    download=True,
)

print("Training samples: ",len(train_dataset))
print("Testing samples: ",len(test_dataset))

print("Image shape:",train_dataset.data.shape)
print("Label shape:",test_dataset.targets.shape)