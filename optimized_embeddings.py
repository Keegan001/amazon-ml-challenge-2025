import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel
import timm
from torchvision import transforms
from tqdm import tqdm

# ==================== CONFIGURATION ====================
IMAGE_FOLDER = 'train'
OUTPUT_NPZ = 'image_features.npz'           # Dense embeddings
OUTPUT_METADATA = 'image_metadata.csv'      # Categorical features + image names

# Feature extraction settings
USE_CLIP = True           # Extract CLIP embeddings (512 dims)
USE_EFFICIENTNET = True   # Extract EfficientNet embeddings (1280 dims)
USE_CATEGORIES = True     # Extract categorical features (2 features)

# Performance settings
BATCH_SIZE = 32
NUM_WORKERS = 4

# ==================== CATEGORY DEFINITIONS ====================
PRICE_RELEVANT_CATEGORIES = {
    "perceived_quality": [
        "premium luxury packaging with high-end materials and sophisticated design",
        "standard retail packaging with normal quality",
        "budget or economy packaging with low-cost materials"
    ],
    "eco_friendly": [
        "clearly eco-friendly sustainable or recyclable packaging",
        "conventional packaging without eco-friendly signals"
    ]
}

# ==================== MODEL SETUP ====================
print("=" * 70)
print("IMAGE FEATURE EXTRACTOR (NPZ + Metadata)")
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

models = {}

if USE_CLIP:
    print("\nLoading CLIP model...")
    models['clip_model'] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    models['clip_processor'] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    models['clip_model'].eval()
    print("✓ CLIP loaded (512 dims)")

if USE_EFFICIENTNET:
    print("\nLoading EfficientNet model...")
    models['effnet_model'] = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
    models['effnet_model'] = models['effnet_model'].to(device)
    models['effnet_model'].eval()
    
    models['effnet_transform'] = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    print("✓ EfficientNet loaded (1280 dims)")

# Pre-process category text prompts
if USE_CATEGORIES and USE_CLIP:
    print("\nPre-processing category prompts...")
    text_inputs_map = {}
    for category, prompts in PRICE_RELEVANT_CATEGORIES.items():
        text_inputs = models['clip_processor'](text=prompts, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            text_features = models['clip_model'].get_text_features(**text_inputs)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        text_inputs_map[category] = {
            'prompts': prompts,
            'features': text_features
        }
    print(f"✓ Processed {len(PRICE_RELEVANT_CATEGORIES)} categories")

# ==================== DATASET ====================
class ImageDataset(Dataset):
    def __init__(self, image_folder):
        self.image_paths = []
        self.image_names = []
        
        # Collect all images
        for file_name in os.listdir(image_folder):
            if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(image_folder, file_name)
                self.image_paths.append(full_path)
                self.image_names.append(file_name)
        
        print(f"✓ Found {len(self.image_paths)} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            image = Image.open(self.image_paths[idx]).convert("RGB")
            image_name = self.image_names[idx]
            return image, image_name
        except Exception as e:
            print(f"Error loading {self.image_names[idx]}: {e}")
            blank_image = Image.new('RGB', (224, 224), color='white')
            return blank_image, self.image_names[idx]

def collate_fn(batch):
    """Custom collate function to handle different models"""
    images, names = zip(*batch)
    batch_data = {'names': list(names)}
    
    if USE_CLIP:
        clip_inputs = models['clip_processor'](
            images=list(images), 
            return_tensors="pt"
        )['pixel_values']
        batch_data['clip_images'] = clip_inputs
    
    if USE_EFFICIENTNET:
        effnet_images = torch.stack([
            models['effnet_transform'](img) for img in images
        ])
        batch_data['effnet_images'] = effnet_images
    
    return batch_data

# ==================== FEATURE EXTRACTION ====================
def extract_features(image_folder, output_npz, output_metadata):
    """
    Extract image features and save in two files:
    1. NPZ: Dense embeddings for training
    2. CSV: Metadata with categorical features
    """
    
    dataset = ImageDataset(image_folder)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if device == "cuda" else False
    )
    
    # Storage
    all_names = []
    clip_features = [] if USE_CLIP else None
    effnet_features = [] if USE_EFFICIENTNET else None
    categorical_features = {cat: [] for cat in PRICE_RELEVANT_CATEGORIES} if USE_CATEGORIES else None
    
    print("\n" + "=" * 70)
    print("EXTRACTING IMAGE FEATURES")
    print("=" * 70)
    
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Processing images"):
            batch_size = len(batch_data['names'])
            all_names.extend(batch_data['names'])
            
            # CLIP image features
            if USE_CLIP:
                clip_images = batch_data['clip_images'].to(device)
                img_features = models['clip_model'].get_image_features(pixel_values=clip_images)
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                clip_features.append(img_features.cpu().numpy())
                
                # Categorical classification
                if USE_CATEGORIES:
                    for i in range(batch_size):
                        single_img_feat = img_features[i:i+1]
                        
                        for category, data in text_inputs_map.items():
                            text_feat = data['features']
                            similarity = (single_img_feat @ text_feat.T).squeeze(0)
                            best_match_idx = similarity.argmax().item()
                            categorical_features[category].append(best_match_idx)
            
            # EfficientNet features
            if USE_EFFICIENTNET:
                effnet_images = batch_data['effnet_images'].to(device)
                eff_features = models['effnet_model'](effnet_images)
                effnet_features.append(eff_features.cpu().numpy())
    
    # Convert to arrays
    clip_array = np.vstack(clip_features) if clip_features else None
    effnet_array = np.vstack(effnet_features) if effnet_features else None
    
    print("\n" + "=" * 70)
    print("SAVING FEATURES")
    print("=" * 70)
    
    # ===== 1. SAVE DENSE EMBEDDINGS (NPZ) =====
    arrays_to_save = {'image_names': np.array(all_names)}
    
    if clip_array is not None:
        arrays_to_save['clip_features'] = clip_array
        print(f"✓ CLIP features: {clip_array.shape}")
    
    if effnet_array is not None:
        arrays_to_save['effnet_features'] = effnet_array
        print(f"✓ EfficientNet features: {effnet_array.shape}")
    
    np.savez_compressed(output_npz, **arrays_to_save)
    print(f"\n✅ Dense embeddings saved: {output_npz}")
    
    # ===== 2. SAVE METADATA (CSV) =====
    metadata_dict = {'image_name': all_names}
    
    if USE_CATEGORIES and categorical_features:
        for category, values in categorical_features.items():
            metadata_dict[category] = values
    
    df_metadata = pd.DataFrame(metadata_dict)
    df_metadata.to_csv(output_metadata, index=False)
    print(f"✅ Metadata saved: {output_metadata}")
    
    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE!")
    print("=" * 70)
    print(f"Total images processed: {len(all_names)}")
    print(f"\nFiles created:")
    print(f"  1. {output_npz} - Image embeddings (for training)")
    print(f"  2. {output_metadata} - Image metadata (categorical features)")
    print("\n" + "=" * 70)
    
    return len(all_names)

# ==================== MAIN ====================
if __name__ == "__main__":
    num_images = extract_features(IMAGE_FOLDER, OUTPUT_NPZ, OUTPUT_METADATA)
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\n1. Extract text features (if you have text data):")
    print("   python text_feature_extractor.py")
    print("\n2. Combine image + text features:")
    print("   python combine_features.py")
    print("\n3. Train your model:")
    print("   python train_model.py")
    print("\n" + "=" * 70)