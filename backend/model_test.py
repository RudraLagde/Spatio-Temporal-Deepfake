import torch
from model import DeepfakeDetector
import os

# Test 1: Check if the model can be instantiated
print("Testing model instantiation...")
try:
    model = DeepfakeDetector(
        num_frames=32,
        global_dim=1024,
        region_dim=128,
        num_heads=8,
        transformer_layers=4
    )
    print("[SUCCESS] Model instantiated successfully")
except Exception as e:
    print(f"[ERROR] Error instantiating model: {e}")
    exit()

# Test 2: Check if the model file exists
model_path = os.path.join("..", "model", "best_model.pth")
print(f"\nChecking for model file at: {os.path.abspath(model_path)}")
if os.path.exists(model_path):
    print("[SUCCESS] Model file found")

    # Test 3: Check if the model can be loaded
    print("\nTesting model loading...")
    try:
        state_dict = torch.load(model_path, map_location=torch.device('cpu'))
        print(f"[SUCCESS] Model state dict loaded with {len(state_dict)} parameters")

        # Test 4: Try loading state dict into model
        try:
            model.load_state_dict(state_dict, strict=True)
            print("[SUCCESS] Model state loaded successfully with strict=True")
        except Exception as e:
            print(f"[ERROR] Error loading model state: {e}")

    except Exception as e:
        print(f"[ERROR] Error loading model file: {e}")
else:
    print(f"[ERROR] Model file not found at {model_path}")

# Test 5: Test with dummy data
print("\nTesting model with dummy data...")
try:
    # Create dummy tensors matching expected input shapes
    B, T = 1, 32  # Batch size, Time steps
    full_face = torch.randn(B, T, 3, 224, 224)
    eye_patch = torch.randn(B, T, 3, 64, 64)
    nose_patch = torch.randn(B, T, 3, 64, 64)
    mouth_patch = torch.randn(B, T, 3, 64, 64)

    print(f"Input shapes: full_face={full_face.shape}, eye={eye_patch.shape}, nose={nose_patch.shape}, mouth={mouth_patch.shape}")

    # Test forward pass
    model.eval()
    with torch.no_grad():
        output = model(full_face, eye_patch, nose_patch, mouth_patch)
        print(f"[SUCCESS] Forward pass successful, output shape: {output.shape}")
        print(f"Output value: {output.item()}")

except Exception as e:
    print(f"[ERROR] Error in forward pass: {e}")
    import traceback
    traceback.print_exc()

print("\nAll tests completed!")