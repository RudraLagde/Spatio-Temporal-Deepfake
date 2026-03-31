# src/model.py

import torch
import torch.nn as nn
from torchvision import models

class DualBranchEncoder(nn.Module):
    """Encodes a single frame using both RGB and Frequency domains."""
    def __init__(self, embedding_dim=512):
        super().__init__()
        # RGB Branch
        self.rgb_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.rgb_encoder.fc = nn.Linear(self.rgb_encoder.fc.in_features, embedding_dim)
        
        # Frequency Branch
        self.freq_encoder = models.resnet18(weights=None) # No pretrained weights
        self.freq_encoder.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.freq_encoder.fc = nn.Linear(self.freq_encoder.fc.in_features, embedding_dim)

    def forward(self, x_rgb):
        # Frequency transform
        x_freq = torch.fft.fft2(x_rgb, dim=(-2, -1))
        x_freq = torch.fft.fftshift(x_freq, dim=(-2, -1))
        x_freq = torch.abs(x_freq)
        x_freq = (x_freq - x_freq.mean()) / (x_freq.std() + 1e-6) # Normalize

        # Get features
        rgb_features = self.rgb_encoder(x_rgb)
        freq_features = self.freq_encoder(x_freq)
        
        return torch.cat([rgb_features, freq_features], dim=1) # [B, embedding_dim * 2]

class LightweightRegionEncoder(nn.Module):
    """A lightweight CNN to encode facial patches."""
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.encoder = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.encoder.classifier[-1] = nn.Linear(self.encoder.classifier[-1].in_features, embedding_dim)

    def forward(self, x_patches):
        # x_patches: [B*T*num_patches, C, H, W]
        return self.encoder(x_patches)

class DeepfakeDetector(nn.Module):
    """The final Spatio-Temporal model with region-based attention."""
    def __init__(self, num_frames=32, global_dim=1024, region_dim=128, num_heads=8, transformer_layers=4):
        super().__init__()
        self.num_frames = num_frames
        
        # --- Global Path ---
        self.global_encoder = DualBranchEncoder(embedding_dim=global_dim // 2)
        encoder_layer = nn.TransformerEncoderLayer(d_model=global_dim, nhead=num_heads, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames + 1, global_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, global_dim))

        # --- Region Path ---
        self.region_encoder = LightweightRegionEncoder(embedding_dim=region_dim)
        
        # --- Fusion ---
        self.fusion_attention = nn.MultiheadAttention(embed_dim=global_dim, num_heads=num_heads, batch_first=True)
        self.region_projector = nn.Linear(region_dim, global_dim)
        
        # --- Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(global_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.75),
            nn.Linear(512, 1)
        )
        
    def forward(self, full_face, eye_patch, nose_patch, mouth_patch):
        b, t, c, h, w = full_face.shape
        
        # --- Global Path ---
        global_features = self.global_encoder(full_face.view(b * t, c, h, w))
        global_sequence = global_features.view(b, t, -1)
        
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, global_sequence), dim=1)
        x += self.pos_embedding
        
        transformer_out = self.temporal_transformer(x)
        global_cls_output = transformer_out[:, 0] # [B, global_dim]

        # --- Region Path ---
        patches = torch.stack([eye_patch, nose_patch, mouth_patch], dim=2) # [B, T, 3, C, H_p, W_p]
        patches = patches.view(b * t * 3, c, patches.shape[-2], patches.shape[-1])
        
        region_features = self.region_encoder(patches) # [B*T*3, region_dim]
        region_features = region_features.view(b, t, 3, -1) # [B, T, 3, region_dim]
        
        # Average features across frames for simplicity
        region_features_pooled = region_features.mean(dim=1) # [B, 3, region_dim]
        
        # --- Attention Fusion ---
        projected_regions = self.region_projector(region_features_pooled) # [B, 3, global_dim]
        query = global_cls_output.unsqueeze(1) # [B, 1, global_dim]
        
        attended_regions, _ = self.fusion_attention(query, projected_regions, projected_regions)
        attended_regions = attended_regions.squeeze(1) # [B, global_dim]
        
        # --- Final Classification ---
        final_features = torch.cat([global_cls_output, attended_regions], dim=1)
        return self.classifier(final_features)