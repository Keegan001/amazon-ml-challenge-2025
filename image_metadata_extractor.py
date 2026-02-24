import os
import pandas as pd
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch

# --- Configuration ---
# Set the folder path based on your image structure (e.g., 'train').
IMAGE_FOLDER = 'test'
OUTPUT_CSV = 'images_metadata_test.csv' # Output file for all classification results

# Define ALL classification categories as a dictionary of lists.
# CLIP will select the best-matching prompt from each list for every image.
CLASSIFICATION_CATEGORIES = {
    # 1. Container Type
    "container_type": [
        "The container is a wicker basket",
        "The container is a cardboard box",
        "The container is a plastic bag",
        "The container is a glass jar or bottle",
        "No clear container is visible"
    ],
    # 2. Decorative Elements
    "decorative_elements": [
        "The packaging includes a ribbon or bow",
        "The packaging is covered in shrink wrap or cellophane",
        "The packaging has significant decorative elements like logos or patterns",
        "The packaging is plain with no notable decorative elements"
    ],
    # 3. Eco-Friendly Signals
    "eco_friendly": [
        "The packaging strongly signals that it is eco-friendly, biodegradable, or recyclable",
        "The packaging appears conventional and does not signal eco-friendliness",
    ],
    # 4. Packaging Layer
    "packaging_layer": [
        "This is primary packaging, directly holding the product (e.g., a bottle or wrapper)",
        "This is secondary packaging, holding multiple primary units or acting as a shipping box",
    ],
    # 5. Perceived Quality
    "perceived_quality": [
        "This is premium or luxury packaging (high-end materials, sophisticated design)",
        "This is normal or standard retail packaging",
        "This is cheap or low-cost packaging (low-quality material)",
    ]
}

# --- Setup ---
print("Loading CLIP model and processor...")
try:
    # Use GPU if available, otherwise use CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Using a common CLIP model (ViT-B/32)
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print(f"CLIP model loaded on device: {device}")
except Exception as e:
    print(f"Error loading CLIP model: {e}. Ensure 'torch' and 'transformers' are installed.")
    exit()

# Pre-process ALL text prompts once and store them along with their prompts
print("Pre-processing text prompts for all categories...")
text_inputs_map = {}
for category, prompts in CLASSIFICATION_CATEGORIES.items():
    valid_prompts = [p for p in prompts if p.strip()] 
    if not valid_prompts:
        print(f"Warning: Category '{category}' has no valid prompts and will be skipped.")
        continue
    text_inputs_map[category] = {
        'prompts': valid_prompts,
        'tensors': processor(text=valid_prompts, return_tensors="pt", padding=True).to(device)
    }
print("Text prompts processed.")


def classify_image(image_path: str, text_inputs_map: dict) -> dict:
    """
    Classifies the image across all defined categories using CLIP.
    Returns a dictionary where keys are category names and values are the best-match prompts.
    """
    results = {}
    try:
        # Load and convert image to RGB
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"  [ERROR] Could not open image {image_path}: {e}")
        # Return error message for all categories if image load fails
        return {cat: "ERROR: Could not load image file" for cat in text_inputs_map}

    # Process the image once
    image_inputs = processor(images=image, return_tensors="pt").to(device)

    with torch.no_grad():
        image_features = model.get_image_features(**image_inputs)
        # Normalize the image feature
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # Iterate through all categories
        for category, data in text_inputs_map.items():
            text_features_tensors = data['tensors']
            text_features = model.get_text_features(**text_features_tensors)
            
            # Normalize text features
            text_features /= text_features.norm(dim=-1, keepdim=True)

            # Calculate cosine similarity scores
            similarity = (image_features @ text_features.T).squeeze(0)
            
            # Get the index of the highest similarity score
            best_match_index = similarity.argmax().item()
            
            # Store the corresponding meaning (the best-matching prompt)
            results[category] = data['prompts'][best_match_index]
            
    return results


def process_images_to_csv(folder_path: str, output_file: str, text_inputs_map: dict):
    """
    Walks through the image folder, performs multi-classification for each image, 
    and writes the results to a CSV file.
    """
    if not os.path.isdir(folder_path):
        print(f"Error: Folder '{folder_path}' not found. Please create it and place your images inside.")
        return

    results = []
    print(f"\nStarting multi-classification for images in '{folder_path}'...")
    
    # Use os.walk to recursively find all files in the directory
    for root, _, files in os.walk(folder_path):
        for file_name in files:
            # Check for common image file extensions
            if file_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(root, file_name)
                print(f"Processing: {file_name}")

                classifications = classify_image(full_path, text_inputs_map)

                # Create the row dictionary and include all classifications
                row = {'image_name': file_name}
                row.update(classifications)
                results.append(row)
    
    # Write results to CSV using pandas
    if results:
        df = pd.DataFrame(results)
        df.to_csv(output_file, index=False)
        print(f"\n✅ Successfully processed {len(results)} images.")
        # The CSV will have columns: image_name, container_type, decorative_elements, eco_friendly, packaging_layer, perceived_quality
        print(f"Output saved to: {output_file}")
    else:
        print("\n⚠️ No images found or processed. CSV not created.")


if __name__ == "__main__":
    if text_inputs_map:
        process_images_to_csv(IMAGE_FOLDER, OUTPUT_CSV, text_inputs_map)
    else:
        print("Fatal Error: No valid classification categories were defined or processed.")