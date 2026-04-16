from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import yaml
from common import (
    SPP,
    SPPF,
    Bottleneck,
    Concat,
    Conv,
    Detect,
    DySample,
    GlobalAttention,
    SimAM,
)


class YOLO(nn.Module):
    """YOLO network builder that reads YAML config and assembles modules."""

    def __init__(self, cfg_path: str, ch: int = 3, nc: int = 80):
        """
        Initialize YOLO model from config file.

        Args:
            cfg_path: Path to model YAML config file
            ch: Number of input channels (default: 3 for RGB)
            nc: Number of detection classes (default: 80)
        """
        super().__init__()
        self.yaml = self._load_yaml(cfg_path)
        self.nc = nc
        self.ch = ch
        self.model = self._build_model()
        self.initialize_weights()

    @staticmethod
    def _load_yaml(cfg_path: str) -> Dict:
        """Load YAML configuration file."""
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _build_model(self) -> nn.Sequential:
        """Build model layers from YAML configuration."""
        layers = []
        layer_list = self.yaml.get("backbone", []) + self.yaml.get("head", [])

        prev_ch = self.ch

        for i, layer_cfg in enumerate(layer_list):
            layer_type = layer_cfg.get("type", "")

            if layer_type == "Conv":
                out_ch = layer_cfg.get("out_channels", prev_ch)
                kernel_size = layer_cfg.get("kernel_size", 3)
                stride = layer_cfg.get("stride", 1)
                padding = layer_cfg.get("padding", 1)
                module = Conv(prev_ch, out_ch, kernel_size, stride, padding)
                prev_ch = out_ch

            elif layer_type == "Bottleneck":
                out_ch = layer_cfg.get("out_channels", prev_ch)
                module = Bottleneck(prev_ch, out_ch)
                prev_ch = out_ch

            elif layer_type == "SPP":
                module = SPP(prev_ch, prev_ch)

            elif layer_type == "SPPF":
                module = SPPF(prev_ch, prev_ch)

            elif layer_type == "GlobalAttention":
                module = GlobalAttention(prev_ch)

            elif layer_type == "DySample":
                scale_factor = layer_cfg.get("scale_factor", 2)
                module = DySample(prev_ch, scale=scale_factor)

            elif layer_type == "SimAM":
                module = SimAM()

            elif layer_type == "Concat":
                module = Concat(axis=layer_cfg.get("axis", 1))

            elif layer_type == "Detect":
                module = Detect(self.nc, prev_ch)

            else:
                continue

            layers.append(module)

        return nn.Sequential(*layers)

    def initialize_weights(self):
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass through the model.

        Args:
            x: Input tensor of shape (batch_size, 3, height, width)

        Returns:
            List of output tensors (predictions from different scales)
        """
        outputs = []
        for layer in self.model:
            if isinstance(layer, Detect):
                outputs.append(layer(x))
            else:
                x = layer(x)
                outputs.append(x)

        return outputs

    def load_pretrained(self, weights_path: str):
        """Load pretrained weights."""
        if Path(weights_path).exists():
            self.load_state_dict(torch.load(weights_path))
            print(f"Loaded pretrained weights from {weights_path}")
        else:
            print(f"Weight file not found: {weights_path}")

    def save_model(self, save_path: str):
        """Save model weights."""
        torch.save(self.state_dict(), save_path)
        print(f"Model saved to {save_path}")


def create_model(
    cfg_path: str,
    num_classes: int = 80,
    pretrained: bool = False,
    weights_path: str = None,
) -> YOLO:
    """
    Factory function to create YOLO model.

    Args:
        cfg_path: Path to YAML config file
        num_classes: Number of classes to detect
        pretrained: Whether to load pretrained weights
        weights_path: Path to pretrained weights

    Returns:
        Initialized YOLO model
    """
    model = YOLO(cfg_path, nc=num_classes)

    if pretrained and weights_path:
        model.load_pretrained(weights_path)

    return model


if __name__ == "__main__":
    # Example usage
    model = create_model("GDS-YOLO.yaml", num_classes=6)
    print(model)

    # Test forward pass
    x = torch.randn(1, 3, 640, 640)
    outputs = model(x)
    print(f"Output shapes: {[o.shape for o in outputs]}")
