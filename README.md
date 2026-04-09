# Spam Detection - Comprehensive Machine Learning Pipeline

## Project Overview

This project implements a complete machine learning pipeline for email spam detection using the UCI Spambase dataset. It evolved from basic exploratory data analysis (EDA) and baseline models into a sophisticated system incorporating 15 modern ML best practices, with special attention to preventing data leakage.

## Dataset

**UCI Spambase Dataset**
- **Total Samples**: 4,601 emails
- **Features**: 57 (48 word frequencies + 3 char frequencies + 3 capital run length metrics)
- **Target**: Binary classification (0 = Ham, 1 = Spam)
- **Class Distribution**: 
  - Ham (0): 2,788 samples (60.6%)
  - Spam (1): 1,813 samples (39.4%)
  - Balance Ratio: 65% (well-balanced)

## Project Files

### Main Scripts
- **`spamDetection.py`** - Original baseline implementation with EDA and simple Naive Bayes/SVM models
- **`spamDetectionImprovedVersion.py`** - Complete ML pipeline with all 15 improvements and proper data leakage prevention

### Visualizations Generated
1. **01_class_distribution.png** - Class imbalance analysis
2. **02_feature_ranges.png** - Feature ranges and scaling necessity
3. **03_correlation_heatmap_top15.png** - Feature correlations with target
4. **04_baseline_comparison.png** - Baseline Naive Bayes vs SVM performance
5. **05_feature_importance.png** - Mutual information & F-scores (training data only)
6. **06_feature_count_comparison.png** - Optimal feature count analysis (10-57 features)
7. **07_comprehensive_evaluation.png** - All model metrics, confusion matrices, and ROC curves
8. **08_precision_recall_curves.png** - Precision-Recall trade-off curves for all models
9. **09_efficiency_comparison.png** - Training and prediction time comparison

## 15 ML Improvements Implemented

1. **Feature Scaling** - StandardScaler for feature normalization (+0.43% improvement)
2. **Feature Selection** - SelectKBest with mutual information and F-scores
3. **Hyperparameter Tuning** - GridSearchCV with cross-validation
4. **Cross-Validation** - StratifiedKFold (5-fold) for robust evaluation
5. **Class Imbalance Handling** - Class weights balanced to handle 60-40 split
6. **Multiple Models** - 6 model variants (SVM, Naive Bayes, Logistic Regression, Random Forest)
7. **Comprehensive Evaluation** - Accuracy, Precision, Recall, F1, ROC-AUC metrics
8. **Threshold Analysis** - Precision-Recall trade-off at different decision thresholds
9. **Error Analysis** - False Positive/Negative rates and confusion matrices
10. **Efficiency Comparison** - Training and prediction time benchmarking
11. **Statistical Comparison** - Cross-validation statistics with means and std
12. **Precision-Recall Curves** - Visualization for all models
13. **ROC-AUC Analysis** - Complete ROC curve comparison
14. **Pipeline Implementation** - Proper Scikit-learn Pipeline architecture
15. **Data Leakage Prevention** - Feature selection happens WITHIN CV folds, not before

## Critical Data Leakage Fix

The original implementation had a critical flaw: **feature selection happened before cross-validation**, causing training data information to leak into feature selection decisions.

### Solution Implemented:
```
BEFORE (Data Leakage):
1. Train-test split
2. Fit SelectKBest on entire X_train
3. Transform X_train with learned selector
4. Cross-validate models on transformed data ❌ LEAKAGE

AFTER (Proper Pipeline):
1. Train-test split
2. Create Pipeline([Scaler → SelectKBest → Model])
3. GridSearchCV handles Pipeline with CV folds
4. SelectKBest fits ONLY on each CV fold's training data ✓ NO LEAKAGE
```

## Model Performance Results

### Best Performing Model: Random Forest
| Metric | Score |
|--------|-------|
| Accuracy | 94.25% |
| Precision | 94.54% |
| Recall | 90.63% |
| F1 Score | 92.55% |
| ROC-AUC | 98.38% |

### Optimal Features: 40 features (F1: 91.34%)

### Model Comparison
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Random Forest | 94.24% | 94.54% | 90.63% | **92.55%** | 98.38% |
| Logistic Regression | 92.62% | 91.78% | 89.26% | 90.50% | 96.84% |
| SVM (Best) | 92.18% | 92.17% | 87.60% | 89.83% | 97.11% |
| SVM (Balanced) | 91.75% | 90.42% | 88.43% | 89.41% | 96.75% |
| Logistic Reg (Balanced) | 92.07% | 88.98% | 91.18% | 90.07% | 97.04% |
| Naive Bayes | 81.22% | 69.23% | 94.21% | 79.81% | 94.71% |

## Key Findings

### Feature Scaling
- Features have vastly different ranges (0 to 15,841)
- Capital run length features dominate with ranges > 1000
- StandardScaler provides +0.43% improvement

### Top 10 Most Important Features (Mutual Information)
1. char_freq_$ (0.2048)
2. char_freq_! (0.1991)
3. capital_run_length_longest (0.1930)
4. word_freq_your (0.1765)
5. capital_run_length_average (0.1692)
6. word_freq_free (0.1480)
7. word_freq_remove (0.1415)
8. capital_run_length_total (0.1302)
9. word_freq_hp (0.1232)
10. word_freq_money (0.1216)

### Data Characteristics
- **Sparsity**: 50 features are >50% zeros (sparse data)
- **Correlations**: 3 highly correlated feature pairs (|r| > 0.8)
- **Class Balance**: Well-balanced (65% minority/majority ratio)

## Requirements

```
Python 3.8+
pandas
numpy
matplotlib
seaborn
scikit-learn
ucimlrepo
```

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn ucimlrepo
```

## Usage

### Run Complete Pipeline
```bash
python spamDetectionImprovedVersion.py
```

### Run Baseline Analysis Only
```bash
python spamDetection.py
```

## Expected Output

The script generates:
- 9 visualization PNG files (01-09)
- Comprehensive console output showing:
  - EDA statistics
  - Baseline model comparison
  - Feature importance analysis
  - Feature count optimization results
  - Hyperparameter tuning results
  - Model evaluation metrics
  - Threshold analysis
  - Error analysis
  - Efficiency comparison
  - Cross-validation statistics

## Execution Time

- **Total Runtime**: ~2-3 minutes (varies by machine)
- **Feature Count Evaluation**: Tests 7 different feature counts (10, 15, 20, 30, 40, 50, 57)
- **GridSearchCV Tuning**: Tested multiple hyperparameter combinations for each model
- **Cross-Validation**: 5-fold stratified cross-validation

## Architecture

### Data Pipeline
```
Raw Data (4,601 × 57)
    ↓
Train-Test Split (80-20, stratified)
    ↓
Train Set (3,680 samples) | Test Set (921 samples)
    ↓
[For each CV fold]:
  - StandardScaler (fit only on fold's training data)
  - SelectKBest (fit only on fold's training data)
  - Model (trained on fold's training data)
    ↓
Evaluate on test set (unseen by any preprocessing)
```

### Models Tested
1. **Support Vector Machine (SVM)** - Linear & RBF kernels
   - Hyperparameters: C, kernel, gamma
   
2. **Gaussian Naive Bayes**
   - Hyperparameter: var_smoothing
   
3. **Logistic Regression**
   - Hyperparameter: C (regularization)
   
4. **Random Forest**
   - Hyperparameters: n_estimators, max_depth, min_samples_split

### Class Imbalance Handling
- Computed balanced class weights: {0: 0.825, 1: 1.269}
- Applied to SVM and Logistic Regression
- Random Forest handles naturally with feature-based splitting

## Validation Strategy

- **Train-Test Split**: 80% train (stratified), 20% test (unseen)
- **Cross-Validation**: 5-fold stratified with GridSearchCV
- **Feature Selection**: Happens within CV folds (prevents leakage)
- **Threshold Analysis**: Evaluated at 5 different decision thresholds (0.3-0.7)

## Key Insights

1. **Random Forest is superior** - Best F1 (92.55%), lowest error rates
   - FP Rate: 3.41%, FN Rate: 9.37%
   
2. **Feature selection matters** - Optimal at 40 features
   - Using all 57 features slightly hurts performance (likely noise)
   - 40 features achieves best F1 balance
   
3. **Scaling is important** - +0.43% improvement for distance-based models
   - Not needed for tree-based models
   
4. **Threshold tuning is valuable** - Can optimize for precision vs recall
   - Default 0.5: F1=92.55%
   - Threshold 0.4: F1=92.37% (better recall)
   - Threshold 0.6: F1=92.33% (better precision)

5. **Cross-validation prevents overfitting** - Proper pipeline architecture ensures
   - No information leakage from training to feature selection
   - Stable, generalizable estimates
   - Reproducible results

## Future Improvements

- Ensemble methods combining multiple models
- Deep learning approaches (neural networks)
- Handling class imbalance with SMOTE/class weights exploration
- Recursive Feature Elimination (RFE)
- Advanced hyperparameter tuning (Bayesian optimization)
- Feature engineering (interaction terms, polynomial features)
- Cost-sensitive learning (higher penalty for false positives)

## References

- UCI Spambase Dataset: https://archive.ics.uci.edu/ml/datasets/spambase
- Scikit-learn Documentation: https://scikit-learn.org/
- Best Practices in ML: https://developers.google.com/machine-learning/guides/rules-of-ml

## Author

Introductory ML Course - Mini Project Assignment

## License

This project uses the publicly available UCI Spambase dataset for educational purposes.

---

**Note**: All preprocessing, feature selection, and model training are conducted within cross-validation folds to ensure no data leakage occurs. Results represent true generalization performance on held-out test data.
