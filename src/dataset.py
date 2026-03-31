import torch
from torch.utils.data import Dataset
import os
import glob
from torchvision import transforms

# --- We need to use these in the transform ---
IMG_SIZE = 224
PATCH_SIZE = 64

class DeepfakeDataset(Dataset):
    def __init__(self, data_path, is_train=False):
        self.real_files = glob.glob(os.path.join(data_path, 'real', '*.pt'))
        self.fake_files = glob.glob(os.path.join(data_path, 'fake', '*.pt'))
        self.all_files = self.real_files + self.fake_files
        self.is_train = is_train
        
        self.labels = []
        for file_path in self.all_files:
            if os.path.basename(os.path.dirname(file_path)) == 'fake':
                self.labels.append(0.0)
            else:
                self.labels.append(1.0)
                
        # --- Define base transforms first ---
        self.transform_full = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor() # Just convert
        ])
        self.transform_patch = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor() # Just convert
        ])

        if self.is_train:
            # If training, OVERWRITE with aggressive augmentation pipelines
            self.transform_full = transforms.Compose([
                transforms.ToPILImage(), # Input is uint8 tensor
                
                # --- START OF CHANGE ---
                # Removed JPEG and Posterize transforms as they aren't in your torchvision version
                # --- END OF CHANGE ---

                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.RandomAutocontrast(p=0.5),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.5),
                transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor() # Converts PIL back to [0,1] float tensor
            ])
            
            self.transform_patch = transforms.Compose([
                transforms.ToPILImage(), # Input is uint8 tensor

                # --- START OF CHANGE ---
                # Removed JPEG and Posterize transforms
                # --- END OF CHANGE ---

                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.RandomAutocontrast(p=0.3),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.3),
                transforms.ToTensor() # Converts PIL back to [0,1] float tensor
            ])
        # --- End of Augmentations ---
        
    def __len__(self):
        return len(self.all_files)

    # --- HELPER FUNCTION ---
    def apply_transform(self, tensor_clip, transform_pipeline):
        """Applies a transform to each frame in a uint8 tensor clip."""
        transformed_frames = []
        for t in range(tensor_clip.shape[0]):
            frame = tensor_clip[t] # [C, H, W] (uint8)
            frame = transform_pipeline(frame) # Outputs [C, H, W] (float32)
            transformed_frames.append(frame)
        return torch.stack(transformed_frames)

    def __getitem__(self, idx):
        file_path = self.all_files[idx]
        data = torch.load(file_path) # Data is loaded as uint8
        label = self.labels[idx]
        
        if self.is_train:
            # Apply TRAIN transforms
            full_face = self.apply_transform(data['full_face'], self.transform_full)
            eye_patch = self.apply_transform(data['eye_patch'], self.transform_patch)
            nose_patch = self.apply_transform(data['nose_patch'], self.transform_patch)
            mouth_patch = self.apply_transform(data['mouth_patch'], self.transform_patch)
        else:
            # For validation/testing, just normalize (convert to float and divide)
            full_face = data['full_face'].float() / 255.0
            eye_patch = data['eye_patch'].float() / 255.0
            nose_patch = data['nose_patch'].float() / 255.0
            mouth_patch = data['mouth_patch'].float() / 255.0

        return {
            "full_face": full_face,
            "eye_patch": eye_patch,
            "nose_patch": nose_patch,
            "mouth_patch": mouth_patch,
            "label": torch.tensor(label, dtype=torch.float32)
        }