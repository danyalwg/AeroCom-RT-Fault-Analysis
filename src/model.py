from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

if __name__ == "__main__" and __package__ is None:
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.config import AppConfig, load_config


class ResidualBlock(nn.Module):
    """Small residual block for stronger spectrogram feature learning."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual convolution."""
        return self.activation(x + self.block(x))


class AeroComCNN(nn.Module):
    """Lightweight CNN for 1-channel spectrogram classification."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        return self.classifier(self.features(x))


class AeroComResNet(nn.Module):
    """Stronger offline CNN for radio-fault spectrogram classification."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ResidualBlock(32), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            ResidualBlock(64),
            nn.MaxPool2d(2),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            ResidualBlock(128),
            nn.MaxPool2d(2),
        )
        self.stage4 = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(192, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.classifier(x)


def create_resnet18(num_classes: int) -> nn.Module:
    """Create an offline ResNet18 model adapted for 1-channel spectrograms."""
    try:
        from torchvision.models import resnet18
    except Exception as exc:
        raise RuntimeError("torchvision is required for the optional ResNet18 model.") from exc
    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def create_model(config: AppConfig, model_name: str = "custom_cnn") -> nn.Module:
    """Create a model matching the configured class labels."""
    if model_name == "custom_cnn":
        return AeroComCNN(num_classes=len(config.class_labels))
    if model_name == "aerocom_resnet":
        return AeroComResNet(num_classes=len(config.class_labels))
    if model_name == "resnet18":
        return create_resnet18(num_classes=len(config.class_labels))
    raise ValueError(f"Unknown model name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """Count trainable model parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def save_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    config: AppConfig,
    label_to_index: dict[str, int],
    metrics: dict[str, Any] | None = None,
    model_name: str = "aerocom_resnet",
    feature_type: str = "stft",
) -> Path:
    """Save a PyTorch model checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": model_name,
            "feature_type": feature_type,
            "class_labels": list(config.class_labels),
            "label_to_index": label_to_index,
            "metrics": metrics or {},
            "config": config.to_serializable_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def load_checkpoint(
    checkpoint_path: Path,
    config: AppConfig,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a model checkpoint and return the model plus metadata."""
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    model_name = checkpoint.get("model_name", "custom_cnn")
    model = create_model(config, model_name=model_name)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


if __name__ == "__main__":
    config = load_config()
    model = create_model(config)
    dummy = torch.zeros((1, 1, config.features.image_size[1], config.features.image_size[0]))
    output = model(dummy)
    print(model)
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Trainable parameters: {count_parameters(model):,}")
