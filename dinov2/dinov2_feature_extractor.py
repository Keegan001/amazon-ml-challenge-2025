import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm

# ==================== CONFIGURATION ====================
IMAGE_FOLDER = 'train'
OUTPUT_NPZ = 'image_features.npz'
OUTPUT_METADATA = 'image_metadata.csv'

# DINOv2 model - using larger model for better features
DINOV2_MODEL = 'dinov2_vitl14'  # Changed to Large (1024 dims) for better features

# Performance settings
BATCH_SIZE = 32
NUM_WORKERS = 4

# ==================== ENHANCED CATEGORY DEFINITIONS ====================
# More granular categories that correlate with price
PRICE_RELEVANT_CATEGORIES = {
    "perceived_quality": [
        "premium luxury packaging with high-end materials and sophisticated design",
        "standard retail packaging with normal quality",
        "budget or economy packaging with low-cost materials"
    ],
    "package_size": [
        "small package or single item",
        "medium package or few items",
        "large bulk package or many items",
        "extra large family size or multi-pack"
    ],
    "brand_positioning": [
        "premium brand with elegant design and high-end presentation",
        "mainstream brand with standard professional packaging",
        "value brand with simple economical packaging"
    ],
    "material_quality": [
        "glass or metal containers suggesting premium quality",
        "rigid plastic or cardboard suggesting standard quality",
        "flexible packaging or thin materials suggesting economy"
    ]
}

# ==================== MODEL SETUP ====================
print("=" * 70)
print("SMAPE-OPTIMIZED DINOV2 FEATURE EXTRACTOR")
print("=" * 70)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}")

MODEL_DIMS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536
}

embed_dim = MODEL_DIMS.get(DINOV2_MODEL, 1024)

print(f"\nLoading DINOv2 model: {DINOV2_MODEL}")
print(f"Expected embedding dimension: {embed_dim}")

try:
    dinov2_model = torch.hub.load('facebookresearch/dinov2', DINOV2_MODEL)
    dinov2_model = dinov2_model.to(device)
    dinov2_model.eval()
    print("✓ DINOv2 model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading DINOv2: {e}")
    exit(1)

# Enhanced preprocessing with augmentation for robustness
dinov2_transform = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225]),
])

# Load CLIP for enhanced categorical features
USE_CLIP_FOR_CATEGORIES = True
clip_model = None
clip_processor = None

if USE_CLIP_FOR_CATEGORIES:
    try:
        from transformers import CLIPProcessor, CLIPModel
        print("\nLoading CLIP for category classification...")
        clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        clip_model.eval()
        print("✓ CLIP loaded for categorical features")
        
        print("\nPre-processing category prompts...")
        text_inputs_map = {}
        for category, prompts in PRICE_RELEVANT_CATEGORIES.items():
            text_inputs = clip_processor(text=prompts, return_tensors="pt", padding=True).to(device)
            
            with torch.no_grad():
                text_features = clip_model.get_text_features(**text_inputs)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            text_inputs_map[category] = {
                'prompts': prompts,
                'features': text_features
            }
        print(f"✓ Processed {len(PRICE_RELEVANT_CATEGORIES)} categories")
    except ImportError:
        print("⚠️  transformers not installed, skipping categorical features")
        USE_CLIP_FOR_CATEGORIES = False

# ==================== DATASET ====================
class ImageDataset(Dataset):
    def __init__(self, image_folder):
        self.image_paths = []
        self.image_names = []
        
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
    images, names = zip(*batch)
    batch_data = {'names': list(names)}
    
    dinov2_images = torch.stack([dinov2_transform(img) for img in images])
    batch_data['dinov2_images'] = dinov2_images
    
    if USE_CLIP_FOR_CATEGORIES:
        clip_inputs = clip_processor(
            images=list(images), 
            return_tensors="pt"
        )['pixel_values']
        batch_data['clip_images'] = clip_inputs
    
    return batch_data

# ==================== FEATURE EXTRACTION ====================
def extract_features(image_folder, output_npz, output_metadata):
    dataset = ImageDataset(image_folder)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        collate_fn=collate_fn,
        pin_memory=True if device == "cuda" else False
    )
    
    all_names = []
    dinov2_features = []
    categorical_features = {cat: [] for cat in PRICE_RELEVANT_CATEGORIES}
    clip_confidence_scores = {cat: [] for cat in PRICE_RELEVANT_CATEGORIES}
    
    print("\n" + "=" * 70)
    print("EXTRACTING FEATURES FOR SMAPE OPTIMIZATION")
    print("=" * 70)
    
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Processing images"):
            batch_size = len(batch_data['names'])
            all_names.extend(batch_data['names'])
            
            # DINOv2 features
            dinov2_images = batch_data['dinov2_images'].to(device)
            dino_features = dinov2_model(dinov2_images)
            dinov2_features.append(dino_features.cpu().numpy())
            
            # Enhanced CLIP categorical classification with confidence scores
            if USE_CLIP_FOR_CATEGORIES:
                clip_images = batch_data['clip_images'].to(device)
                img_features = clip_model.get_image_features(pixel_values=clip_images)
                img_features = img_features / img_features.norm(dim=-1, keepdim=True)
                
                for i in range(batch_size):
                    single_img_feat = img_features[i:i+1]
                    
                    for category, data in text_inputs_map.items():
                        text_feat = data['features']
                        similarity = (single_img_feat @ text_feat.T).squeeze(0)
                        
                        # Store both class and confidence
                        best_match_idx = similarity.argmax().item()
                        confidence = similarity[best_match_idx].item()
                        
                        categorical_features[category].append(best_match_idx)
                        clip_confidence_scores[category].append(confidence)
            else:
                for category in PRICE_RELEVANT_CATEGORIES:
                    categorical_features[category].extend([0] * batch_size)
                    clip_confidence_scores[category].extend([0.0] * batch_size)
    
    dinov2_array = np.vstack(dinov2_features)
    
    print("\n" + "=" * 70)
    print("SAVING FEATURES")
    print("=" * 70)
    
    # Save dense embeddings
    arrays_to_save = {
        'image_names': np.array(all_names),
        'dinov2_features': dinov2_array
    }
    
    print(f"✓ DINOv2 features: {dinov2_array.shape}")
    print(f"  → Model: {DINOV2_MODEL}")
    print(f"  → Dimension: {dinov2_array.shape[1]}")
    
    np.savez_compressed(output_npz, **arrays_to_save)
    print(f"\n✅ Dense embeddings saved: {output_npz}")
    
    # Save enhanced metadata with confidence scores
    metadata_dict = {'image_name': all_names}
    
    for category, values in categorical_features.items():
        metadata_dict[category] = values
        metadata_dict[f'{category}_confidence'] = clip_confidence_scores[category]
    
    df_metadata = pd.DataFrame(metadata_dict)
    df_metadata.to_csv(output_metadata, index=False)
    print(f"✅ Enhanced metadata saved: {output_metadata}")
    
    # Statistics
    print("\n" + "=" * 70)
    print("FEATURE STATISTICS")
    print("=" * 70)
    
    print(f"\n📊 DINOv2 Embeddings:")
    print(f"   Shape: {dinov2_array.shape}")
    print(f"   Mean: {dinov2_array.mean():.4f}")
    print(f"   Std: {dinov2_array.std():.4f}")
    
    if USE_CLIP_FOR_CATEGORIES:
        print(f"\n📊 Enhanced Categorical Features:")
        for category in PRICE_RELEVANT_CATEGORIES:
            values = categorical_features[category]
            confidences = clip_confidence_scores[category]
            print(f"\n   {category}:")
            for i, prompt in enumerate(PRICE_RELEVANT_CATEGORIES[category]):
                count = sum(1 for v in values if v == i)
                pct = 100 * count / len(values)
                avg_conf = np.mean([c for v, c in zip(values, confidences) if v == i]) if count > 0 else 0
                print(f"     [{i}] {count:5d} ({pct:5.1f}%) - Avg Conf: {avg_conf:.3f}")
    
    print("\n" + "=" * 70)
    print("EXTRACTION COMPLETE!")
    print("=" * 70)
    
    return len(all_names)

if __name__ == "__main__":
    num_images = extract_features(IMAGE_FOLDER, OUTPUT_NPZ, OUTPUT_METADATA)
    
    print("\n" + "=" * 70)
    print("NEXT STEPS FOR SMAPE OPTIMIZATION")
    print("=" * 70)
    print("\n1. Run SMAPE-optimized analysis:")
    print("   python smape_optimized_analysis.py")
    print("\n2. Key SMAPE optimizations:")
    print("   → Custom SMAPE loss function")
    print("   → Quantile regression for robustness")
    print("   → Log-transform with SMAPE tuning")
    print("   → Ensemble models optimized for SMAPE")
    print("\n" + "=" * 70)