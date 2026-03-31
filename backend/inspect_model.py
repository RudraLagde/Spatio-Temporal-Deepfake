import torch

# Load the state dict to inspect
state_dict = torch.load("../model/best_model.pth", map_location=torch.device('cpu'))

# Print the keys to see the model architecture
print("Keys in the model state_dict:")
for key in state_dict.keys():
    print(f"  {key}")
    
# Print some shapes to understand the architecture
print("\nDetailed information about some layers:")
for key, tensor in state_dict.items():
    if 'weight' in key or 'bias' in key:
        print(f"  {key}: {tensor.shape}")