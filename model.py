import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_v2_s


class Model02(nn.Module):
    """Pure EfficientNetV2-S adapter for ECG classification."""

    def __init__(self, num_classes):
        super().__init__()
        
        # EfficientNetV2-S backbone
        backbone = efficientnet_v2_s(weights=None)
        
        # 2. Classifier (Pure EfficientNet)
        # We remove the metadata concatenation to match "Original" simple architecture.
        self.ecg_features = backbone.features
        self.ecg_pool = backbone.avgpool
        ecg_out_dim = backbone.classifier[-1].in_features  # 1280 for V2-S

        self.classifier = nn.Sequential(
            nn.Linear(ecg_out_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
            # nn.Sigmoid(),  <-- Removed for Single-Label (CrossEntropyLoss expects logits)
        )

    def forward(self, x_meta, y_ecg):
        # x_meta is kept in signature for compatibility with training loop unpacking, but ignored.
        
        # y_ecg: (B, 12, 1000, 1) or similar.
        
        # Move to (B, 1, 12, 1000) for Conv2d input (C_in=1, H=12, W=1000)
        # Permute: (B, 12, 1000, 1) -> (B, 1, 12, 1000)
        y = y_ecg.permute(0, 3, 1, 2) 
        
        # Resize to 224x224
        y = F.interpolate(y, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Duplicate the 1 grayscale channel into 3 RGB channels (B, 3, 224, 224)
        y = y.repeat(1, 3, 1, 1)
        
        y = self.ecg_features(y)
        y = self.ecg_pool(y).flatten(1)          # -> (B, ecg_out_dim)
            
        return self.classifier(y)
