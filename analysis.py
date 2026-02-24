import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

# ==================== CONFIGURATION ====================
# Input files
IMAGE_METADATA = 'output_optimized\\image_metadata.csv'
TRAIN_CSV = 'train.csv'  # Your original CSV with prices

# ==================== LOAD DATA ====================
print("=" * 70)
print("FEATURE-PRICE CORRELATION ANALYSIS")
print("=" * 70)

print("\nLoading data...")
img_metadata = pd.read_csv(IMAGE_METADATA)
train_df = pd.read_csv(TRAIN_CSV)

print(f"✓ Image metadata: {img_metadata.shape}")
print(f"✓ Train data: {train_df.shape}")

# Merge to get prices with image features
merged = img_metadata.merge(train_df[['image_link', 'price']], 
                             left_on='image_name', 
                             right_on='image_link', 
                             how='inner')

if len(merged) == 0:
    # Try alternative merge on filename only
    print("\nAttempt 1 failed. Trying to extract filename from image_link...")
    train_df['filename'] = train_df['image_link'].str.split('/').str[-1]
    merged = img_metadata.merge(train_df[['filename', 'price']], 
                                 left_on='image_name', 
                                 right_on='filename', 
                                 how='inner')

print(f"✓ Merged data: {merged.shape} rows")

if len(merged) == 0:
    print("\nERROR: Could not merge data!")
    print("Image metadata 'image_name' column sample:")
    print(img_metadata['image_name'].head())
    print("\nTrain CSV 'image_link' column sample:")
    print(train_df['image_link'].head())
    exit(1)

# ==================== ANALYZE CATEGORICAL FEATURES ====================
print("\n" + "=" * 70)
print("CATEGORICAL FEATURE ANALYSIS")
print("=" * 70)

categorical_features = ['perceived_quality', 'eco_friendly']

for feature in categorical_features:
    if feature in merged.columns:
        print(f"\n📊 {feature.upper()}:")
        print("-" * 70)
        
        # Price statistics by category
        stats = merged.groupby(feature)['price'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
        print(stats)
        
        # Map to labels
        if feature == 'perceived_quality':
            label_map = {0: 'Premium', 1: 'Standard', 2: 'Budget'}
        elif feature == 'eco_friendly':
            label_map = {0: 'Eco-friendly', 1: 'Conventional'}
        
        merged[f'{feature}_label'] = merged[feature].map(label_map)
        
        # Calculate correlation
        if merged[feature].nunique() > 1:
            corr, p_value = spearmanr(merged[feature], merged['price'])
            print(f"\nSpearman Correlation: {corr:.4f} (p-value: {p_value:.4e})")
            
            if abs(corr) < 0.1:
                print("⚠️  WEAK correlation - feature may not be very predictive")
            elif abs(corr) < 0.3:
                print("✓ MODERATE correlation - feature has some predictive power")
            else:
                print("✅ STRONG correlation - feature is highly predictive")

# ==================== VISUALIZE DISTRIBUTIONS ====================
print("\n" + "=" * 70)
print("CREATING VISUALIZATIONS")
print("=" * 70)

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Image Feature vs Price Analysis', fontsize=16, fontweight='bold')

# 1. Perceived Quality vs Price
if 'perceived_quality' in merged.columns:
    ax1 = axes[0, 0]
    box_data = [merged[merged['perceived_quality'] == i]['price'].values 
                for i in sorted(merged['perceived_quality'].unique())]
    labels = ['Premium', 'Standard', 'Budget'][:len(box_data)]
    
    ax1.boxplot(box_data, labels=labels)
    ax1.set_title('Price Distribution by Perceived Quality', fontweight='bold')
    ax1.set_ylabel('Price ($)')
    ax1.set_xlabel('Quality Category')
    ax1.grid(True, alpha=0.3)

# 2. Eco-friendly vs Price
if 'eco_friendly' in merged.columns:
    ax2 = axes[0, 1]
    box_data = [merged[merged['eco_friendly'] == i]['price'].values 
                for i in sorted(merged['eco_friendly'].unique())]
    labels = ['Eco-friendly', 'Conventional'][:len(box_data)]
    
    ax2.boxplot(box_data, labels=labels)
    ax2.set_title('Price Distribution by Eco-friendliness', fontweight='bold')
    ax2.set_ylabel('Price ($)')
    ax2.set_xlabel('Eco Category')
    ax2.grid(True, alpha=0.3)

# 3. Distribution of categories
if 'perceived_quality' in merged.columns:
    ax3 = axes[1, 0]
    quality_counts = merged['perceived_quality_label'].value_counts()
    ax3.bar(quality_counts.index, quality_counts.values, color=['#2ecc71', '#3498db', '#e74c3c'])
    ax3.set_title('Distribution of Perceived Quality', fontweight='bold')
    ax3.set_ylabel('Count')
    ax3.set_xlabel('Quality Category')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels
    for i, (label, count) in enumerate(quality_counts.items()):
        pct = count / len(merged) * 100
        ax3.text(i, count, f'{pct:.1f}%', ha='center', va='bottom', fontweight='bold')

# 4. Price vs Quality scatter with trend
if 'perceived_quality' in merged.columns:
    ax4 = axes[1, 1]
    
    for quality in sorted(merged['perceived_quality'].unique()):
        subset = merged[merged['perceived_quality'] == quality]
        label = ['Premium', 'Standard', 'Budget'][quality]
        color = ['#2ecc71', '#3498db', '#e74c3c'][quality]
        ax4.scatter(subset['perceived_quality'] + np.random.normal(0, 0.05, len(subset)), 
                   subset['price'], alpha=0.5, label=label, color=color, s=20)
    
    # Add mean lines
    for quality in sorted(merged['perceived_quality'].unique()):
        mean_price = merged[merged['perceived_quality'] == quality]['price'].mean()
        color = ['#2ecc71', '#3498db', '#e74c3c'][quality]
        ax4.hlines(mean_price, quality - 0.3, quality + 0.3, 
                  colors=color, linewidth=3, label=f'Mean: ${mean_price:.2f}')
    
    ax4.set_title('Price vs Perceived Quality (Scatter)', fontweight='bold')
    ax4.set_ylabel('Price ($)')
    ax4.set_xlabel('Quality Category')
    ax4.set_xticks([0, 1, 2])
    ax4.set_xticklabels(['Premium', 'Standard', 'Budget'])
    ax4.legend()
    ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_price_analysis.png', dpi=300, bbox_inches='tight')
print("✅ Visualization saved: feature_price_analysis.png")

# ==================== SAMPLE ANALYSIS ====================
print("\n" + "=" * 70)
print("SAMPLE PRODUCT ANALYSIS")
print("=" * 70)

# Analyze the three examples you provided
sample_products = [
    "51mo8htwTHL.jpg",  # La Victoria Green Taco Sauce - $4.89
    "71YtriIHAAL.jpg",  # Salerno Cookies - $13.12
    "Bear Creek"         # Bear Creek Soup - (price not shown)
]

print("\nLooking for your sample products...")

for product_hint in sample_products:
    # Find matching rows
    matches = merged[merged['image_name'].str.contains(product_hint, case=False, na=False)]
    
    if len(matches) > 0:
        for idx, row in matches.iterrows():
            print(f"\n📦 Product: {row['image_name']}")
            print(f"   Price: ${row['price']:.2f}")
            if 'perceived_quality' in row:
                quality_labels = {0: 'Premium', 1: 'Standard', 2: 'Budget'}
                print(f"   Perceived Quality: {quality_labels[row['perceived_quality']]}")
            if 'eco_friendly' in row:
                eco_labels = {0: 'Eco-friendly', 1: 'Conventional'}
                print(f"   Eco-friendly: {eco_labels[row['eco_friendly']]}")

# ==================== INSIGHTS & RECOMMENDATIONS ====================
print("\n" + "=" * 70)
print("INSIGHTS & RECOMMENDATIONS")
print("=" * 70)

# Check if quality correlates correctly with price
if 'perceived_quality' in merged.columns:
    premium_price = merged[merged['perceived_quality'] == 0]['price'].mean()
    standard_price = merged[merged['perceived_quality'] == 1]['price'].mean()
    budget_price = merged[merged['perceived_quality'] == 2]['price'].mean()
    
    print("\n💡 Expected Pattern: Premium > Standard > Budget")
    print(f"   Actual: Premium=${premium_price:.2f}, Standard=${standard_price:.2f}, Budget=${budget_price:.2f}")
    
    if premium_price > standard_price > budget_price:
        print("   ✅ GOOD: Categories align with price expectations!")
    elif premium_price > budget_price:
        print("   ⚠️  PARTIAL: Premium is pricier than budget, but standard is off")
    else:
        print("   ❌ PROBLEM: Categories don't align with price!")
        print("   Possible reasons:")
        print("      - CLIP struggles with product packaging aesthetics")
        print("      - Package size matters more than visual quality")
        print("      - Brand/text is more important than image")

# Check eco-friendly correlation
if 'eco_friendly' in merged.columns:
    eco_price = merged[merged['eco_friendly'] == 0]['price'].mean()
    conv_price = merged[merged['eco_friendly'] == 1]['price'].mean()
    
    print("\n💡 Eco-friendly products are typically more expensive")
    print(f"   Eco-friendly: ${eco_price:.2f}")
    print(f"   Conventional: ${conv_price:.2f}")
    
    if eco_price > conv_price:
        print("   ✅ GOOD: Eco products are pricier (as expected)")
    else:
        print("   ⚠️  WARNING: Eco products are cheaper (unexpected)")

# Overall recommendation
print("\n" + "=" * 70)
print("RECOMMENDATIONS")
print("=" * 70)

corr_quality = abs(spearmanr(merged['perceived_quality'], merged['price'])[0]) if 'perceived_quality' in merged.columns else 0
corr_eco = abs(spearmanr(merged['eco_friendly'], merged['price'])[0]) if 'eco_friendly' in merged.columns else 0

print(f"\nCategorical Feature Strength:")
print(f"  • Perceived Quality: {corr_quality:.3f}")
print(f"  • Eco-friendly: {corr_eco:.3f}")

if corr_quality < 0.15 and corr_eco < 0.15:
    print("\n⚠️  WARNING: Categorical features are WEAK predictors!")
    print("\n💡 Recommendations:")
    print("   1. ✅ Keep using CLIP/EfficientNet embeddings (full 1792 dims)")
    print("      → They capture subtle patterns categories miss")
    print("   2. ✅ ADD text features (product name, description)")
    print("      → Text likely contains brand, size, quantity info")
    print("   3. ⚠️  Consider REMOVING categorical features")
    print("      → They add noise without predictive value")
    print("   4. 💡 ADD engineered features:")
    print("      → Extract 'Value' (72.0 Fl Oz) → quantity")
    print("      → Extract 'Pack of 6' → multi-pack indicator")
    print("      → Extract brand name from 'Item Name'")
elif max(corr_quality, corr_eco) < 0.25:
    print("\n✓ Categorical features have MODERATE predictive power")
    print("   → Keep them, but focus on embeddings + text features")
else:
    print("\n✅ Categorical features are STRONG predictors!")
    print("   → Great! Your model will benefit from interpretability")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)
print("\nFiles created:")
print("  • feature_price_analysis.png - Visual analysis")
print("\nNext: Review the chart and decide on feature engineering strategy")
print("=" * 70)