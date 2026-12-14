# Dry Bean Type Classification

Automatically classifying dry beans into **7 varieties** from 16 shape measurements taken by a camera system. The project compares 11 classifiers, tests four ways of handling class imbalance, and serves the final model through a **Streamlit** app.

**[Try the live app](https://suneha-bean-classifier.streamlit.app/)**: enter bean measurements (or pre-fill a typical bean) and get the predicted type with a confidence score for each class.

![Train vs test accuracy](train_vs_test_accuracy.png)

## Problem
An agriculture company sorts beans **manually**, which is slow, costly and inconsistent. Can a model classify Seker, Barbunya, Bombay, Cali, Dermason, Horoz and Sira beans accurately for *every* variety, in real time?

## Data
13,611 beans with 16 numeric features: size (area, perimeter, axis lengths), shape (aspect ratio, eccentricity, roundness, compactness) and 4 shape factors. The data is in `Dry_Beans_Dataset.xlsx` ([UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset)).

## Approach
1. **EDA:** distributions, box plots by class, correlation heatmap and pairplot. The classes are moderately imbalanced (Bombay 4%, Dermason 26%), and many features are highly collinear.
2. **Cleaning:** no missing values. 68 duplicates removed. IQR outliers analysed but **kept**, because they are mostly genuinely large Bombay beans, and removing them would erase that class's signal.
3. **Preprocessing:** Yeo-Johnson **PowerTransformer** to fix skew (it beat StandardScaler for SVM, KNN and Logistic Regression) and a stratified 80/20 split.
4. **Models (5-fold stratified CV):** Logistic Regression, Decision Tree, Random Forest, Extra Trees, KNN, SVM, Naive Bayes, Hist Gradient Boosting, AdaBoost, and Voting and Stacking ensembles.
5. **Class imbalance:** SMOTE, random oversampling and random undersampling (implemented in NumPy), plus class weighting, all applied inside the CV training folds only.
6. **Tuning:** GridSearchCV (SVM) and RandomizedSearchCV (Random Forest, Hist Gradient Boosting).

## Key results
| Model | Train Acc | Test Acc | Test F1 (macro) | Overfitting |
|---|---|---|---|---|
| **Tuned SVM (RBF), recommended** | 0.940 | **0.924** | **0.935** | No |
| Soft Voting (LR + SVM + RF) | 0.957 | 0.925 | 0.936 | Yes (slight) |
| Logistic Regression | 0.928 | 0.920 | 0.930 | No |
| Tuned Hist Gradient Boosting | 0.953 | 0.922 | 0.933 | Yes |
| Random Forest | 1.000 | 0.920 | 0.931 | Yes |
| Decision Tree | 1.000 | 0.897 | 0.911 | Yes |
| Naive Bayes | 0.894 | 0.897 | 0.908 | No |

- **SVM generalises best:** 92.4% test accuracy with a train-test gap under 2 points. The tree models memorise the training data (100% train accuracy).
- **Bombay is classified perfectly.** Most errors are **Dermason ↔ Sira** (95 of 204 test errors), two varieties that look almost identical in shape.
- **Imbalance treatment is a trade-off, not a free win:** SMOTE and class weights raise Barbunya recall (0.93 → 0.94) but lower Dermason recall (0.94 → 0.92), and overall macro-F1 drops slightly. The real challenge is overlapping classes, not imbalance.
- **Tuning** more than halved Gradient Boosting's overfitting gap (7.0 → 3.1 points). SVM's defaults were already near-optimal.

![Confusion matrix](confusion_matrix.png)

![Per-class recall by imbalance method](imbalance_recall.png)

## Business recommendation
Deploy the tuned SVM for automated sorting. For quality control, route beans predicted as Dermason or Sira **with low confidence** to a quick manual check. This keeps most of the labour saving while protecting accuracy on the hardest pair. Adding colour or texture features from the camera is the most promising next step.

## Run the app
**Live:** https://suneha-bean-classifier.streamlit.app/

Or run it locally:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
| File | Contents |
|---|---|
| `Dry_Bean_Classification.ipynb` | Full analysis, with outputs |
| `app.py` | Streamlit classifier UI |
| `bean_classifier.joblib` | Trained tuned-SVM pipeline used by the app |
| `Dry_Beans_Dataset.xlsx` | Dataset |
| `requirements.txt` | Python dependencies |

**Tools:** Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Streamlit
