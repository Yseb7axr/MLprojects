# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# Visualization settings
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (8, 5)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv("C:/Users/Joeseb7a.DESKTOP-O58PJ04/Downloads/bank-full.csv", sep=';')

print("=" * 60)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 60)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

print("\nDuplicated Rows:")
print(df.duplicated().sum())

print("\nTarget Distribution:")
print(df['y'].value_counts())

print("\nTarget Percentage:")
print(df['y'].value_counts(normalize=True) * 100)


# ============================================================
# 4. TARGET DISTRIBUTION VISUALIZATION
# ============================================================

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x='y',
    hue='y',
    palette='Set2',
    legend=False
)

plt.title("Target Variable Distribution")
plt.xlabel("Subscription")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()


# ============================================================
# 5. DATA PREPROCESSING
# ============================================================

# Remove duplicated rows if they exist
df = df.drop_duplicates().copy()

# Remove duration to avoid data leakage
df = df.drop(columns=['duration'], errors='ignore')

# Separate features and target
X = df.drop(columns=['y'])

# Encode target variable
y = df['y'].map({
    'no': 0,
    'yes': 1
})

# Identify numerical and categorical columns
numerical_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)


# ============================================================
# 6. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ============================================================
# 7. BUILD PREPROCESSING PIPELINES
# ============================================================

# Numerical preprocessing
numerical_pipeline = Pipeline(steps=[

    ('imputer', SimpleImputer(strategy='median')),

    ('scaler', StandardScaler())

])


# Categorical preprocessing
categorical_pipeline = Pipeline(steps=[

    ('imputer', SimpleImputer(strategy='most_frequent')),

    ('encoder', OneHotEncoder(
        handle_unknown='ignore'
    ))

])


# Combine both pipelines
preprocessor = ColumnTransformer(
    transformers=[

        ('numerical',
         numerical_pipeline,
         numerical_features),

        ('categorical',
         categorical_pipeline,
         categorical_features)

    ]
)


# ============================================================
# 8. BUILD LOGISTIC REGRESSION MODEL
# ============================================================

model = Pipeline(steps=[

    ('preprocessor', preprocessor),

    ('classifier', LogisticRegression(
        max_iter=2000,
        random_state=42
    ))

])


# ============================================================
# 9. TRAIN MODEL
# ============================================================

print("\nTraining Logistic Regression Model...")

model.fit(X_train, y_train)

print("Model Trained Successfully!")


# ============================================================
# 10. MAKE PREDICTIONS
# ============================================================

# Predicted classes
y_pred = model.predict(X_test)

# Predicted probabilities for positive class
y_prob = model.predict_proba(X_test)[:, 1]


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

pr_auc = average_precision_score(
    y_test,
    y_prob
)


# ============================================================
# 12. RESULTS SUMMARY DATAFRAME
# ============================================================

results = pd.DataFrame({

    'Metric': [
        'Accuracy',
        'Precision',
        'Recall',
        'F1 Score',
        'ROC-AUC',
        'PR-AUC'
    ],

    'Score': [
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        pr_auc
    ]

})

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

print(results.to_string(index=False))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=['No', 'Yes'],
        zero_division=0
    )
)


# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No', 'Yes'],
    yticklabels=['No', 'Yes']
)

plt.title("Confusion Matrix - Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()
plt.show()


# ============================================================
# 14. ROC CURVE
# ============================================================

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    name=f"Logistic Regression (AUC = {roc_auc:.3f})"
)

plt.title("ROC Curve")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 15. PRECISION-RECALL CURVE
# ============================================================

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_prob,
    name="Logistic Regression"
)

plt.title("Precision-Recall Curve")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 16. FINAL MODEL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL PROJECT SUMMARY")
print("=" * 60)

print(f"Dataset Size: {df.shape[0]} rows")

print(f"Training Samples: {len(X_train)}")

print(f"Testing Samples: {len(X_test)}")

print(f"Accuracy: {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall: {recall:.4f}")

print(f"F1 Score: {f1:.4f}")

print(f"ROC-AUC: {roc_auc:.4f}")

print(f"PR-AUC: {pr_auc:.4f}")

print("\nProject Completed Successfully!")
