from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ========== STEP 1 & 2: Load dataset ==========
spambase = fetch_ucirepo(id=94)
X = spambase.data.features
y = spambase.data.targets.iloc[:, 0]  # Convert to 1D series

print("="*70)
print("SPAM DETECTION - EXPLORATORY DATA ANALYSIS & BASELINE MODELS")
print("="*70)
print(f"\nDataset Shape: {X.shape}")
print(f"Target Shape: {y.shape}")
print(f"Missing values: {X.isnull().sum().sum()}")

# ========== EDA: CLASS DISTRIBUTION ==========
print("\n" + "="*70)
print("CLASS DISTRIBUTION")
print("="*70)
class_counts = y.value_counts()
print(class_counts)
balance_ratio = class_counts.min() / class_counts.max()
print(f"Balance ratio: {balance_ratio:.2%} (minority/majority)")

# Plot
fig, ax = plt.subplots(figsize=(8, 5))
class_counts.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'])
ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Class')
ax.set_ylabel('Count')
ax.set_xticklabels(['Ham (0)', 'Spam (1)'], rotation=0)
plt.tight_layout()
plt.savefig('01_class_distribution.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Saved: 01_class_distribution.png")

# ========== EDA: FEATURE SUMMARY ==========
print("\n" + "="*70)
print("FEATURE SUMMARY STATISTICS")
print("="*70)
feature_stats = X.describe().T
feature_stats['range'] = feature_stats['max'] - feature_stats['min']
feature_stats['std'] = X.std()
print(feature_stats[['count', 'mean', 'std', 'min', 'max', 'range']])

# ========== EDA: FEATURE SCALING ANALYSIS ==========
print("\n" + "="*70)
print("FEATURE SCALING ANALYSIS")
print("="*70)
print(f"Min value across all features: {X.values.min():.4f}")
print(f"Max value across all features: {X.values.max():.4f}")
print(f"Mean of std deviations: {X.std().mean():.4f}")

# Identify features with very different ranges
ranges = X.max() - X.min()
print(f"\nFeatures with highest range: {ranges.nlargest(3).index.tolist()}")
print(f"Ranges: {ranges.nlargest(3).values}")
print(f"\nFeatures with lowest range: {ranges.nsmallest(3).index.tolist()}")
print(f"Ranges: {ranges.nsmallest(3).values}")

# Plot feature ranges
fig, ax = plt.subplots(figsize=(12, 6))
ranges.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
ax.set_title('Feature Ranges (Max - Min)', fontsize=14, fontweight='bold')
ax.set_xlabel('Feature')
ax.set_ylabel('Range')
plt.tight_layout()
plt.savefig('02_feature_ranges.png', dpi=100, bbox_inches='tight')
plt.close()
print("✓ Saved: 02_feature_ranges.png")

# ========== EDA: CORRELATION ANALYSIS ==========
print("\n" + "="*70)
print("CORRELATION ANALYSIS")
print("="*70)

# Combine X and y for correlation
data_with_target = X.copy()
data_with_target['target'] = y.values

# Top features correlated with target
correlations = data_with_target.corr()['target'].drop('target').abs().sort_values(ascending=False)
print(f"\nTop 10 features most correlated with target:")
print(correlations.head(10))

# Full correlation heatmap (use subset if too many features)
n_features = X.shape[1]
if n_features <= 30:
    corr_matrix = data_with_target.corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0, ax=ax, 
                square=True, cbar_kws={'label': 'Correlation'})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('03_correlation_heatmap.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: 03_correlation_heatmap.png")
else:
    # Top correlated features heatmap
    top_features = correlations.head(15).index.tolist() + ['target']
    corr_subset = data_with_target[top_features].corr()
    fig, ax = plt.subplots(figsize=(10, 9))
    sns.heatmap(corr_subset, cmap='coolwarm', center=0, ax=ax,
                square=True, cbar_kws={'label': 'Correlation'})
    ax.set_title('Top 15 Features Correlation with Target', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('03_correlation_heatmap_top15.png', dpi=100, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: 03_correlation_heatmap_top15.png")

# ========== EDA: KEY OBSERVATIONS ==========
print("\n" + "="*70)
print("KEY EDA OBSERVATIONS")
print("="*70)

# Class balance
if balance_ratio < 0.3:
    obs_balance = "⚠️  HIGHLY IMBALANCED - Minority class <30% of majority"
elif balance_ratio < 0.5:
    obs_balance = "⚠️  MODERATELY IMBALANCED - Class balance needs consideration"
else:
    obs_balance = "✓ WELL-BALANCED - Classes are fairly evenly distributed"
print(f"1. Class Balance: {obs_balance}")

# Feature scale
high_range_feats = (ranges > 100).sum()
if high_range_feats > len(X.columns) * 0.3:
    obs_scale = "⚠️  SCALING RECOMMENDED - Many features have vastly different ranges"
else:
    obs_scale = "✓ Moderate range variation - Scaling may still improve model performance"
print(f"2. Feature Scaling: {obs_scale}")
print(f"   → {high_range_feats}/{len(X.columns)} features have range > 100")

# Sparsity
zero_ratios = (X == 0).sum() / len(X)
sparse_features = (zero_ratios > 0.5).sum()
if sparse_features > 0:
    print(f"3. Sparsity: ⚠️  {sparse_features} features are >50% zeros (sparse)")
else:
    print(f"3. Sparsity: ✓ No highly sparse features detected")

# Feature correlations
high_corr_pairs = []
corr_matrix = data_with_target.corr()
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        if abs(corr_matrix.iloc[i, j]) > 0.8:
            high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
print(f"4. Feature Correlation: Found {len(high_corr_pairs)} highly correlated feature pairs (|r| > 0.8)")

print("\n" + "="*70)
print("SPAM DETECTION - BASELINE MODEL COMPARISON")
print("="*70)

# ========== STEP 3: Train-test split ==========
print("\n" + "="*70)
print("TRAIN-TEST SPLIT")
print("="*70)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")
print(f"✓ Stratification preserved: class distribution maintained")

# ========== BASELINE MODEL 1: Naive Bayes ==========
print("\n" + "="*70)
print("BASELINE MODEL 1: GAUSSIAN NAIVE BAYES")
print("="*70)

# Step 4: Train Naive Bayes
nb = GaussianNB()
nb.fit(X_train, y_train)

# Step 5: Evaluate Naive Bayes
y_pred_nb = nb.predict(X_test)
acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb)
rec_nb = recall_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb)
cm_nb = confusion_matrix(y_test, y_pred_nb)

print(f"Accuracy:  {acc_nb:.4f}")
print(f"Precision: {prec_nb:.4f}")
print(f"Recall:    {rec_nb:.4f}")
print(f"F1 Score:  {f1_nb:.4f}")
print(f"\nConfusion Matrix:\n{cm_nb}")

# ========== BASELINE MODEL 2: SVM ==========
print("\n" + "="*70)
print("BASELINE MODEL 2: SUPPORT VECTOR MACHINE (SVM)")
print("="*70)

# Step 6: Scale data (IMPORTANT for SVM)
print("\n⚠️  Scaling data for SVM...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Data scaled using StandardScaler")

# Step 7: Train SVM
svm = SVC(kernel='linear')
svm.fit(X_train_scaled, y_train)

# Step 8: Evaluate SVM
y_pred_svm = svm.predict(X_test_scaled)
acc_svm = accuracy_score(y_test, y_pred_svm)
prec_svm = precision_score(y_test, y_pred_svm)
rec_svm = recall_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm)
cm_svm = confusion_matrix(y_test, y_pred_svm)

print(f"Accuracy:  {acc_svm:.4f}")
print(f"Precision: {prec_svm:.4f}")
print(f"Recall:    {rec_svm:.4f}")
print(f"F1 Score:  {f1_svm:.4f}")
print(f"\nConfusion Matrix:\n{cm_svm}")

# ========== STEP 9: Comparison Table ==========
print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)

results = pd.DataFrame({
    "Model": ["Naive Bayes", "SVM"],
    "Accuracy": [acc_nb, acc_svm],
    "Precision": [prec_nb, prec_svm],
    "Recall": [rec_nb, rec_svm],
    "F1 Score": [f1_nb, f1_svm]
})

print("\n" + results.to_string(index=False))

# Find best model
best_model = results.loc[results['F1 Score'].idxmax(), 'Model']
print(f"\n🏆 Best Model: {best_model} (highest F1 score)")

# ========== Visualization: Model Comparison ==========
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Metric comparison
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
nb_scores = [acc_nb, prec_nb, rec_nb, f1_nb]
svm_scores = [acc_svm, prec_svm, rec_svm, f1_svm]

x = np.arange(len(metrics))
width = 0.35

ax = axes[0, 0]
ax.bar(x - width/2, nb_scores, width, label='Naive Bayes', color='#3498db', alpha=0.8)
ax.bar(x + width/2, svm_scores, width, label='SVM', color='#e74c3c', alpha=0.8)
ax.set_ylabel('Score')
ax.set_title('Model Performance Metrics Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics, rotation=15)
ax.legend()
ax.set_ylim([0, 1])
ax.grid(axis='y', alpha=0.3)

# Confusion Matrix - Naive Bayes
ax = axes[0, 1]
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
ax.set_title('Naive Bayes - Confusion Matrix')
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
ax.set_xticklabels(['Ham', 'Spam'])
ax.set_yticklabels(['Ham', 'Spam'])

# Confusion Matrix - SVM
ax = axes[1, 0]
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Reds', ax=ax, cbar=False)
ax.set_title('SVM - Confusion Matrix')
ax.set_ylabel('True Label')
ax.set_xlabel('Predicted Label')
ax.set_xticklabels(['Ham', 'Spam'])
ax.set_yticklabels(['Ham', 'Spam'])

# F1 Score Detail
ax = axes[1, 1]
models = ['Naive Bayes', 'SVM']
f1_scores = [f1_nb, f1_svm]
colors = ['#3498db', '#e74c3c']
bars = ax.bar(models, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=2)
ax.set_ylabel('F1 Score')
ax.set_title('F1 Score Comparison (Primary Metric)')
ax.set_ylim([0, 1])
for bar, score in zip(bars, f1_scores):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{score:.4f}', ha='center', va='bottom', fontweight='bold')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('04_baseline_comparison.png', dpi=100, bbox_inches='tight')
plt.close()
print("\n✓ Saved: 04_baseline_comparison.png")

print("\n" + "="*70)
print("✅ BASELINE ANALYSIS COMPLETE")
print("="*70)