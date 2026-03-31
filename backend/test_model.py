import torch
from model import DeepfakeDetector

# Create a model instance
model = DeepfakeDetector(num_frames=32)

# Print model architecture
print("Model created successfully!")
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

# Test with dummy inputs that match the expected format
B, T, C, H, W = 1, 32, 3, 224, 224  # Batch, Time, Channels, Height, Width
dummy_full_face = torch.randn(B, T, C, H, W)
dummy_eye_patch = torch.randn(B, T, C, 64, 64)  # Eye patch size
dummy_nose_patch = torch.randn(B, T, C, 64, 64)  # Nose patch size
dummy_mouth_patch = torch.randn(B, T, C, 64, 64)  # Mouth patch size

print("Testing model with dummy inputs...")
try:
    output = model(dummy_full_face, dummy_eye_patch, dummy_nose_patch, dummy_mouth_patch)
    print(f"Model output shape: {output.shape}")
    print("Model test passed!")
except Exception as e:
    print(f"Model test failed: {e}")

# Now try to load the actual model weights
print("\nTrying to load state dict...")
try:
    state_dict = torch.load("../model/best_model.pth", map_location=torch.device('cpu'))
    model.load_state_dict(state_dict, strict=False)  # Use strict=False to allow partial loading
    print("State dict loaded successfully with strict=False")
except Exception as e:
    print(f"Failed to load state dict: {e}")