from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import joblib

print("*"*60)
print("REAL WORLD BREAST CANCER XAMPLE")
print("*"*60)

cancer = load_breast_cancer()
x=cancer.data
y=cancer.target

print("Shape of x:",x.shape)
print(cancer.data)

x_train, x_test, y_train, y_test=train_test_split(x,y,test_size=0.3,random_state=42)

scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)

svm=SVC(kernel='rbf',C=10,gamma='scale',random_state=42)
svm.fit(x_train_scaled,y_train)

# Make predictions
y_pred = svm.predict(x_test_scaled)

print(f"Training accuracy: {svm.score(x_train_scaled,y_train):.4f}")
print(f"Testing accuracy:{accuracy_score(y_test,y_pred):.4f}")

plt.figure(figsize=(10, 6))

# Select two features for visualization (example: feature 0 and 1)
X_vis = x[:, :2]
X_train_vis = x_train[:, :2]

h = 0.02
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)

# Mean of remaining features (feature index 2 to 29)
mean_other_features = np.mean(x_train[:, 2:], axis=0)

# Repeat remaining features for each grid point
num_grid_points = xx.ravel().shape[0]
other_features = np.tile(mean_other_features, (num_grid_points, 1))

# Combine grid with remaining features
grid = np.c_[xx.ravel(), yy.ravel(), other_features]

# Scale using the SAME scaler
grid_scaled = scaler.transform(grid)

# Predict
z = svm.predict(grid_scaled)
z = z.reshape(xx.shape)

# Plot decision boundary
plt.contourf(xx, yy, z, alpha=0.3, cmap='magma')

# Plot data points
scatter = plt.scatter(
    X_vis[:, 0],
    X_vis[:, 1],
    c=y,
    cmap='magma',
    edgecolors='k',
    s=50
)

# Plot support vectors (only first 2 dimensions)
plt.scatter(
    svm.support_vectors_[:, 0],
    svm.support_vectors_[:, 1],
    s=200,
    facecolors='none',
    edgecolors='green',
    linewidths=2,
    label='Support Vectors'
)

plt.xlabel('Feature 1 (e.g., Mean Radius)')
plt.ylabel('Feature 2 (e.g., Mean Texture)')
plt.title('SVM Decision Boundary – Breast Cancer Dataset')
plt.legend()
plt.colorbar(scatter)
plt.grid(True)
plt.show()

print(f"classification report:{classification_report(y_test,y_pred,target_names=['Malignant','Benign'])}")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.xticks(ticks=[0.5, 1.5], labels=['Malignant', 'Benign'])
plt.yticks(ticks=[0.5, 1.5], labels=['Malignant', 'Benign'], rotation=0)
plt.title('Confusion Matrix for Breast Cancer Prediction')
plt.show()

# Save the trained models
joblib.dump(svm, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Models saved successfully!")