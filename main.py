# Import Libraries

import pandas as pd  # type: ignore
import numpy as np  # type: ignore
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Visualization Style
sns.set_style("whitegrid")


# ==========================================
# 2. Load Dataset
# ==========================================

df = pd.read_csv("dataset/twitter.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# ==========================================
# 3. Data Preprocessing
# ==========================================

# Remove missing values

df = df.dropna()

# Remove duplicates
df = df.drop_duplicates()

# Select a sample because the dataset is very large
df = df.sample(n=10000, random_state=42)

print("\nSample Shape:", df.shape)

# Features and Target
X = df[["longitude", "latitude", "timestamp"]]
y = df["timezone"]

print("\nTarget Distribution:")
print(y.value_counts())


# ==========================================
# 4. Exploratory Data Analysis (EDA)
# ==========================================

# 4.1 Timezone Distribution

plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="timezone",
    order=sorted(df["timezone"].unique())
)

plt.title("Timezone Distribution")
plt.xlabel("Timezone")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# 4.2 Geographical Distribution

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="longitude",
    y="latitude",
    hue="timezone",
    palette="tab10",
    alpha=0.6,
    s=15
)

plt.title("Geographical Distribution by Timezone")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend(title="Timezone", bbox_to_anchor=(1.02, 1))
plt.tight_layout()
plt.show()


# 4.3 Timestamp Distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="timestamp",
    bins=40,
    kde=False
)

plt.title("Timestamp Distribution")
plt.xlabel("Timestamp")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()


# 4.4 Correlation Heatmap

plt.figure(figsize=(8, 6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation")
plt.tight_layout()
plt.show()


# ==========================================
# 5. Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================================
# 6. Build SVM Model
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),

    ("svm", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    ))
])


# ==========================================
# 7. Train Model
# ==========================================

print("\nTraining SVM Model...")

model.fit(X_train, y_train)

print("Training Completed!")


# ==========================================
# 8. Predictions
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 9. Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ==========================================
# 10. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=model.classes_,
    yticklabels=model.classes_
)

plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted Timezone")
plt.ylabel("Actual Timezone")
plt.tight_layout()
plt.show()


# ==========================================
# 11. Actual vs Predi
# 
# cted
# ==========================================

comparison = pd.DataFrame({
    "Actual": y_test.values[:30],
    "Predicted": y_pred[:30]
})

print("\nActual vs Predicted:")
print(comparison)


# ==========================================
# 12. Final Result
# ==========================================

print("\n================================")
print("SVM Classification Results")
print("================================")

print(f"Accuracy: {accuracy * 100:.2f}%")
print("Kernel: RBF")
print("Target: Timezone")
print("===========================
      =====")