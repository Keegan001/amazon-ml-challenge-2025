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
OUTPUT_CSV = 'unified_features_train.csv'

# Feature extraction settings
USE_CLIP = True           # Extract CLIP embeddings (512 dims)
USE_EFFICIENTNET = True   # Extract EfficientNet embeddings (1280 dims)
USE_CATEGORIES = True     # Extract categorical features (2-3 features)

# Performance settings
BATCH_SIZE = 32
NUM_WORKERS = 4

# ==================== CATEGORY DEFINITIONS ====================
# Only keep price-relevant categories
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
print("=" * 60)
print("UNIFIED MULTIMODAL FEATURE EXTRACTOR")
print("=" * 60)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

# Initialize models based on configuration
models = {}

if USE_CLIP:
    print("\nLoading CLIP model...")
    models['clip_model'] = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    models['clip_processor'] = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    models['clip_model'].eval()
    print("✓ CLIP loaded")

if USE_EFFICIENTNET:
    print("\nLoading EfficientNet model...")
    models['effnet_model'] = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0)
    models['effnet_model'] = models['effnet_model'].to(device)
    models['effnet_model'].eval()
    
    # EfficientNet preprocessing
    models['effnet_transform'] = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    print("✓ EfficientNet loaded")

# Pre-process category text prompts for CLIP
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
class MultimodalDataset(Dataset):
    def __init__(self, image_folder):
        self.image_paths = []
        self.image_names = []
        
        # Collect all images directly from the train folder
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
            # Return blank image as fallback
            blank_image = Image.new('RGB', (224, 224), color='white')
            return blank_image, self.image_names[idx]

def collate_fn(batch):
    """Custom collate function to handle different models"""
    images, names = zip(*batch)
    
    batch_data = {
        'names': list(names)
    }
    
    # Process for CLIP
    if USE_CLIP:
        clip_inputs = models['clip_processor'](
            images=list(images), 
            return_tensors="pt"
        )['pixel_values']
        batch_data['clip_images'] = clip_inputs
    
    # Process for EfficientNet
    if USE_EFFICIENTNET:
        effnet_images = torch.stack([
            models['effnet_transform'](img) for img in images
        ])
        batch_data['effnet_images'] = effnet_images
    
    return batch_data

# ==================== FEATURE EXTRACTION ====================
def extract_all_features(image_folder, output_file):
    """
    Extract unified features using multiple models:
    - CLIP image embeddings (512 dims)
    - EfficientNet embeddings (1280 dims)
    - Categorical features (2 dims)
    """
    
    # Create dataset and dataloader
    dataset = MultimodalDataset(image_folder)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if device == "cuda" else False
    )
    
    # Storage for all features
    all_names = []
    clip_img_features = [] if USE_CLIP else None
    effnet_features = [] if USE_EFFICIENTNET else None
    categorical_features = {cat: [] for cat in PRICE_RELEVANT_CATEGORIES} if USE_CATEGORIES else None
    
    print("\n" + "=" * 60)
    print("EXTRACTING FEATURES")
    print("=" * 60)
    
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Processing batches"):
            batch_size = len(batch_data['names'])
            all_names.extend(batch_data['names'])
            
            # ===== CLIP IMAGE FEATURES =====
            if USE_CLIP:
                clip_images = batch_data['clip_images'].to(device)
                img_features = models['clip_model'].get_image_features(pixel_values=clip_images)
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                clip_img_features.append(img_features.cpu().numpy())
                
                # ===== CATEGORICAL FEATURES =====
                if USE_CATEGORIES:
                    for i in range(batch_size):
                        single_img_feat = img_features[i:i+1]
                        
                        for category, data in text_inputs_map.items():
                            text_feat = data['features']
                            similarity = (single_img_feat @ text_feat.T).squeeze(0)
                            best_match_idx = similarity.argmax().item()
                            categorical_features[category].append(best_match_idx)
            
            # ===== EFFICIENTNET FEATURES =====
            if USE_EFFICIENTNET:
                effnet_images = batch_data['effnet_images'].to(device)
                eff_features = models['effnet_model'](effnet_images)
                effnet_features.append(eff_features.cpu().numpy())
    
    # ==================== COMBINE ALL FEATURES ====================
    print("\nCombining features...")
    
    feature_dict = {'image_name': all_names}
    total_dims = 0
    
    # Add CLIP image features
    if USE_CLIP and clip_img_features:
        clip_img_array = np.vstack(clip_img_features)
        for i in range(clip_img_array.shape[1]):
            feature_dict[f'clip_img_{i}'] = clip_img_array[:, i]
        total_dims += clip_img_array.shape[1]
        print(f"✓ Added CLIP image features: {clip_img_array.shape[1]} dims")
    
    # Add EfficientNet features
    if USE_EFFICIENTNET and effnet_features:
        effnet_array = np.vstack(effnet_features)
        for i in range(effnet_array.shape[1]):
            feature_dict[f'effnet_{i}'] = effnet_array[:, i]
        total_dims += effnet_array.shape[1]
        print(f"✓ Added EfficientNet features: {effnet_array.shape[1]} dims")
    
    # Add categorical features
    if USE_CATEGORIES and categorical_features:
        for category, values in categorical_features.items():
            feature_dict[category] = values
            total_dims += 1
        print(f"✓ Added categorical features: {len(categorical_features)} dims")
    
    # Create DataFrame and save
    df = pd.DataFrame(feature_dict)
    df.to_csv(output_file, index=False)
    
    print("\n" + "=" * 60)
    print("EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"Total samples: {len(all_names)}")
    print(f"Total dimensions: {total_dims}")
    print(f"Output saved to: {output_file}")
    print("\nFeature breakdown:")
    if USE_CLIP:
        print(f"  - CLIP image embeddings: 512 dims")
    if USE_EFFICIENTNET:
        print(f"  - EfficientNet embeddings: 1280 dims")
    if USE_CATEGORIES:
        print(f"  - Categorical features: {len(PRICE_RELEVANT_CATEGORIES)} dims")
    print("=" * 60)

# ==================== MAIN ====================
if __name__ == "__main__":
    extract_all_features(IMAGE_FOLDER, OUTPUT_CSV)