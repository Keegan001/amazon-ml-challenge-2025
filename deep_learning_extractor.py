import os
import pandas as pd
from PIL import Image
import torch
import timm
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import numpy as np

# --- Configuration ---
IMAGE_FOLDER = 'train'
OUTPUT_CSV = 'image_features_train_dl.csv'
BATCH_SIZE = 32  # Adjust based on your GPU memory
NUM_WORKERS = 4  # Parallel data loading

# --- Setup ---
print("Loading EfficientNet model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
model = model.to(device)
model.eval()
print(f"Model loaded on device: {device}")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class ImageDataset(Dataset):
    def __init__(self, folder_path, transform=None):
        self.image_paths = []
        self.image_names = []
        
        # Collect all image paths
        for root, _, files in os.walk(folder_path):
            for file_name in files:
                if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    full_path = os.path.join(root, file_name)
                    self.image_paths.append(full_path)
                    self.image_names.append(file_name)
        
        self.transform = transform
        print(f"Found {len(self.image_paths)} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert("RGB")
            if self.transform:
                image = self.transform(image)
            return image, self.image_names[idx]
        except Exception as e:
            print(f"Error loading {self.image_names[idx]}: {e}")
            # Return a black image as fallback
            return torch.zeros(3, 224, 224), self.image_names[idx]

def extract_features_batch(folder_path, output_file):
    """Extract features using batch processing for speed"""
    
    # Create dataset and dataloader
    dataset = ImageDataset(folder_path, transform=transform)
    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS,
        pin_memory=True if device == "cuda" else False
    )
    
    all_features = []
    all_names = []
    
    print("\nExtracting features...")
    with torch.no_grad():
        for images, names in tqdm(dataloader, desc="Processing batches"):
            images = images.to(device)
            
            # Extract features
            features = model(images)
            
            # Move to CPU and convert to numpy
            features = features.cpu().numpy()
            
            all_features.append(features)
            all_names.extend(names)
    
    # Concatenate all features
    all_features = np.vstack(all_features)
    
    # Create DataFrame with feature columns
    feature_cols = [f'feature_{i}' for i in range(all_features.shape[1])]
    df = pd.DataFrame(all_features, columns=feature_cols)
    df.insert(0, 'image_name', all_names)
    
    # Save to CSV
    df.to_csv(output_file, index=False)
    print(f"\n✅ Successfully processed {len(all_names)} images.")
    print(f"Features shape: {all_features.shape}")
    print(f"Output saved to: {output_file}")

if __name__ == "__main__":
    extract_features_batch(IMAGE_FOLDER, OUTPUT_CSV)