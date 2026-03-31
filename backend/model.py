import torch
import torch.nn as nn
from torchvision import models

class DualBranchEncoder(nn.Module):
    """
    Encodes a single frame using both RGB and Frequency domains.
    Uses ResNet18 as the backbone.
    """
    def __init__(self, embedding_dim=512):
        super().__init__()

        # --- BRANCH 1: RGB (Spatial) ---
        # Use ResNet18 pre-trained on ImageNet
        self.rgb_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Replace the final Fully Connected (FC) layer to output our embedding size
        self.rgb_encoder.fc = nn.Linear(self.rgb_encoder.fc.in_features, embedding_dim)

        # --- BRANCH 2: Frequency (Artifacts) ---
        # Use ResNet18 (no pre-training, as frequency maps look different from natural images)
        self.freq_encoder = models.resnet18(weights=None)

        # Modify first layer: Standard ResNet takes 3 channel images.
        # Frequency maps are also treated as 3 channels here for compatibility.
        # We keep kernel_size=7, stride=2 like the original ResNet.
        self.freq_encoder.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace final FC layer
        self.freq_encoder.fc = nn.Linear(self.freq_encoder.fc.in_features, embedding_dim)

    def forward(self, x_rgb):
        # --- Frequency Transform ---
        # Convert RGB image to Frequency Domain using FFT
        x_freq = torch.fft.fft2(x_rgb, dim=(-2, -1))
        x_freq = torch.fft.fftshift(x_freq, dim=(-2, -1))
        x_freq = torch.abs(x_freq) # Get Magnitude

        # Log scaling can help, but simple normalization is often enough for stability
        x_freq = (x_freq - x_freq.mean()) / (x_freq.std() + 1e-6)

        # --- Pass through Encoders ---
        rgb_features = self.rgb_encoder(x_rgb)       # [B, 512]
        freq_features = self.freq_encoder(x_freq)    # [B, 512]

        # Concatenate: Final size is [B, 1024]
        return torch.cat([rgb_features, freq_features], dim=1)

class LightweightRegionEncoder(nn.Module):
    """
    A lightweight CNN (MobileNetV3) to encode small facial patches (Eyes, Nose, Mouth).
    Shared weights are used across all patch types to save memory.
    """
    def __init__(self, embedding_dim=128):
        super().__init__()
        # MobileNetV3 is very fast and efficient
        self.encoder = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)

        # Replace classifier to output smaller region embeddings
        self.encoder.classifier[-1] = nn.Linear(self.encoder.classifier[-1].in_features, embedding_dim)

    def forward(self, x_patches):
        # Input shape: [Batch * Time * Num_Patches, C, H, W]
        return self.encoder(x_patches)

class DeepfakeDetector(nn.Module):
    """
    The Main Model Class.
    Combines:
    1. Dual-Branch Spatial Encoder (RGB + Freq)
    2. Temporal Transformer (for motion inconsistencies)
    3. Region-Based Attention (Eyes/Nose/Mouth)
    """
    def __init__(self, num_frames=32, global_dim=1024, region_dim=128, num_heads=8, transformer_layers=2):
        super().__init__()
        self.num_frames = num_frames

        # --- 1. Global Feature Extraction ---
        # Outputs 1024 dim vector (512 RGB + 512 Freq)
        self.global_encoder = DualBranchEncoder(embedding_dim=global_dim // 2)

        # --- 2. Temporal Modeling ---
        # Transformer to process the sequence of frames
        encoder_layer = nn.TransformerEncoderLayer(d_model=global_dim, nhead=num_heads, batch_first=True)
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)

        # Learnable tokens
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames + 1, global_dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, global_dim))

        # --- 3. Region Extraction ---
        self.region_encoder = LightweightRegionEncoder(embedding_dim=region_dim)

        # --- 4. Attention Fusion ---
        # Allows the model to "look" at specific regions (eyes vs mouth) based on the global context
        self.fusion_attention = nn.MultiheadAttention(embed_dim=global_dim, num_heads=num_heads, batch_first=True)
        # Projects small region features (128) up to global size (1024) so they can be compared
        self.region_projector = nn.Linear(region_dim, global_dim)

        # --- 5. Final Classifier ---
        self.classifier = nn.Sequential(
            nn.Linear(global_dim * 2, 512), # Input is Global + Attended Regions
            nn.ReLU(),
            nn.Dropout(0.7), # High dropout to fight overfitting
            nn.Linear(512, 1)
        )

    def forward(self, full_face, eye_patch, nose_patch, mouth_patch):
        """
        Args:
            full_face: [B, T, 3, 224, 224]
            patches: [B, T, 3, 64, 64]
        """
        b, t, c, h, w = full_face.shape

        # --- Global Path ---
        # Reshape to process all frames at once: [B*T, C, H, W]
        global_features = self.global_encoder(full_face.view(b * t, c, h, w))

        # Reshape back to sequence: [B, T, 1024]
        global_sequence = global_features.view(b, t, -1)

        # Add CLS token and Positional Embeddings
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, global_sequence), dim=1) # [B, T+1, 1024]
        x += self.pos_embedding

        # Transformer Pass
        transformer_out = self.temporal_transformer(x)
        global_cls_output = transformer_out[:, 0] # Take just the CLS token: [B, 1024]

        # --- Region Path ---
        # Stack patches: [B, T, 3 (eye,nose,mouth), C, H, W]
        patches = torch.stack([eye_patch, nose_patch, mouth_patch], dim=2)

        # Flatten to feed into CNN: [B*T*3, C, H, W]
        patches_flat = patches.view(b * t * 3, c, patches.shape[-2], patches.shape[-1])

        # Extract features
        region_features = self.region_encoder(patches_flat) # [B*T*3, 128]

        # Reshape back: [B, T, 3, 128]
        region_features = region_features.view(b, t, 3, -1)

        # Temporal Average Pooling: combine info across time for each region
        # Result: [B, 3, 128] (One vector for eyes, one for nose, one for mouth per video)
        region_features_pooled = region_features.mean(dim=1)

        # --- Attention Fusion ---
        # Project regions to 1024 dim
        projected_regions = self.region_projector(region_features_pooled) # [B, 3, 1024]

        # Use Global CLS as query to attend to regions
        query = global_cls_output.unsqueeze(1) # [B, 1, 1024]

        attended_regions, _ = self.fusion_attention(query, projected_regions, projected_regions)
        attended_regions = attended_regions.squeeze(1) # [B, 1024]

        # --- Final Classification ---
        # Concatenate Global context + Detail (Region) context
        final_features = torch.cat([global_cls_output, attended_regions], dim=1) # [B, 2048]

        return self.classifier(final_features)