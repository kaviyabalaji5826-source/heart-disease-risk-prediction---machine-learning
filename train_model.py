from ucimlrepo import fetch_ucirepo

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features

y = heart_disease.data.targets

print("Dataset loaded successfully!")
print()
print("Features:")
print(X.head())

print()
print("Target:")
print(y.head())

print()
print("Dataset shape:")
print(X.shape)

print()
print("Column names:")
print(X.columns.tolist())

print()
print("Missing values:")
print(X.isnull().sum())

print()
print("Original target values:")
print(y.iloc[:,0].value_counts().sort_index())

y = (y.iloc[:, 0] > 0).astype(int)

print()
print("Binary target values:")
print(y.value_counts().sort_index())

from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print()
print("Training data shape:")
print(X_train.shape)

print()
print("Testing data shape:")
print(X_test.shape)

print()
print("Training target shape:")
print(y_train.shape)

print()
print("Testing target shape:")
print(y_test.shape)

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()

X_train_imputed = imputer.fit_transform(X_train)

X_test_imputed = imputer.transform(X_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)

X_test_scaled = scaler.transform(X_test_imputed)

print()
print("Preprocessing completed successfully!")

print()
print("Processed training data shape:")
print(X_train_scaled.shape)

print()
print("Processed testing data shape:")
print(X_test_scaled.shape)

from sklearn.linear_model import LogisticRegression


logistic_model = LogisticRegression(max_iter=1000)

logistic_model.fit(X_train_scaled, y_train)

print()
print("Logistic Regression model trained successfully!")

y_pred = logistic_model.predict(X_test_scaled)

print()
print("Predictions:")
print(y_pred[:20])

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

y_prob = logistic_model.predict_proba(X_test_scaled)[:, 1]
roc_auc = roc_auc_score(y_test, y_prob)

print()
print("===== Logistic Regression Evaluation =====")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print()
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print()
print("Classification Report:")
print(classification_report(y_test, y_pred))

import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Disease", "Disease"],
    yticklabels=["No Disease", "Disease"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Logistic Regression - Confusion Matrix")

plt.tight_layout()
plt.show()

from sklearn.tree import DecisionTreeClassifier

# Create Decision Tree model
decision_tree_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5
)

decision_tree_model.fit(X_train_scaled, y_train)

dt_pred = decision_tree_model.predict(X_test_scaled)

dt_prob = decision_tree_model.predict_proba(X_test_scaled)[:, 1]

dt_accuracy = accuracy_score(y_test, dt_pred)
dt_precision = precision_score(y_test, dt_pred)
dt_recall = recall_score(y_test, dt_pred)
dt_f1 = f1_score(y_test, dt_pred)
dt_roc_auc = roc_auc_score(y_test, dt_prob)

print()
print("===== Decision Tree Evaluation =====")
print(f"Accuracy : {dt_accuracy:.4f}")
print(f"Precision: {dt_precision:.4f}")
print(f"Recall   : {dt_recall:.4f}")
print(f"F1 Score : {dt_f1:.4f}")
print(f"ROC-AUC  : {dt_roc_auc:.4f}")

print()
print("Decision Tree Confusion Matrix:")
print(confusion_matrix(y_test, dt_pred))

from sklearn.ensemble import RandomForestClassifier

# Create Random Forest model
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
random_forest_model.fit(X_train_scaled, y_train)

# Make predictions
rf_pred = random_forest_model.predict(X_test_scaled)

# Probability predictions
rf_prob = random_forest_model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_roc_auc = roc_auc_score(y_test, rf_prob)

print()
print("===== Random Forest Evaluation =====")
print(f"Accuracy : {rf_accuracy:.4f}")
print(f"Precision: {rf_precision:.4f}")
print(f"Recall   : {rf_recall:.4f}")
print(f"F1 Score : {rf_f1:.4f}")
print(f"ROC-AUC  : {rf_roc_auc:.4f}")

print()
print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

from sklearn.svm import SVC

# Create SVM model
svm_model = SVC(
    kernel="rbf",
    probability=True,
    random_state=42
)


svm_model.fit(X_train_scaled, y_train)

svm_pred = svm_model.predict(X_test_scaled)

svm_prob = svm_model.predict_proba(X_test_scaled)[:, 1]

svm_accuracy = accuracy_score(y_test, svm_pred)
svm_precision = precision_score(y_test, svm_pred)
svm_recall = recall_score(y_test, svm_pred)
svm_f1 = f1_score(y_test, svm_pred)
svm_roc_auc = roc_auc_score(y_test, svm_prob)

print()
print("===== SVM Evaluation =====")
print(f"Accuracy : {svm_accuracy:.4f}")
print(f"Precision: {svm_precision:.4f}")
print(f"Recall   : {svm_recall:.4f}")
print(f"F1 Score : {svm_f1:.4f}")
print(f"ROC-AUC  : {svm_roc_auc:.4f}")

print()
print("SVM Confusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=5)

knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)

knn_prob = knn_model.predict_proba(X_test_scaled)[:, 1]

knn_accuracy = accuracy_score(y_test, knn_pred)
knn_precision = precision_score(y_test, knn_pred)
knn_recall = recall_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred)
knn_roc_auc = roc_auc_score(y_test, knn_prob)

print()
print("===== KNN Evaluation =====")
print(f"Accuracy : {knn_accuracy:.4f}")
print(f"Precision: {knn_precision:.4f}")
print(f"Recall   : {knn_recall:.4f}")
print(f"F1 Score : {knn_f1:.4f}")
print(f"ROC-AUC  : {knn_roc_auc:.4f}")

print()
print("KNN Confusion Matrix:")
print(confusion_matrix(y_test, knn_pred))

model_results = {
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM",
        "KNN"
    ],
    "Accuracy": [
        accuracy,
        dt_accuracy,
        rf_accuracy,
        svm_accuracy,
        knn_accuracy
    ],
    "Precision": [
        precision,
        dt_precision,
        rf_precision,
        svm_precision,
        knn_precision
    ],
    "Recall": [
        recall,
        dt_recall,
        rf_recall,
        svm_recall,
        knn_recall
    ],
    "F1 Score": [
        f1,
        dt_f1,
        rf_f1,
        svm_f1,
        knn_f1
    ],
    "ROC-AUC": [
        roc_auc,
        dt_roc_auc,
        rf_roc_auc,
        svm_roc_auc,
        knn_roc_auc
    ]
}

import pandas as pd

results_df = pd.DataFrame(model_results)

print()
print("===== MODEL COMPARISON =====")
print(results_df.round(4).to_string(index=False))



plt.figure(figsize=(10, 6))

plt.bar(
    results_df["Model"],
    results_df["Accuracy"]
)

plt.xlabel("Machine Learning Model")
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.xticks(rotation=20)
plt.ylim(0, 1)

plt.tight_layout()
plt.show()

from sklearn.metrics import roc_curve

# Calculate ROC curves
lr_fpr, lr_tpr, _ = roc_curve(y_test, y_prob)
dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_prob)
knn_fpr, knn_tpr, _ = roc_curve(y_test, knn_prob)

plt.figure(figsize=(10, 6))

plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {roc_auc:.3f})")
plt.plot(dt_fpr, dt_tpr, label=f"Decision Tree (AUC = {dt_roc_auc:.3f})")
plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_roc_auc:.3f})")
plt.plot(svm_fpr, svm_tpr, label=f"SVM (AUC = {svm_roc_auc:.3f})")
plt.plot(knn_fpr, knn_tpr, label=f"KNN (AUC = {knn_roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# Random Forest Feature Importance

feature_importance = random_forest_model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": feature_importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print()
print("===== FEATURE IMPORTANCE =====")
print(importance_df.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()

import joblib
import os

# Create models folder if it does not exist
os.makedirs("models", exist_ok=True)

# Save the trained Random Forest model
joblib.dump(
    random_forest_model,
    "models/random_forest_model.pkl"
)


joblib.dump(
    imputer,
    "models/imputer.pkl"
)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

joblib.dump(
    X.columns.tolist(),
    "models/feature_names.pkl"
)

print()
print("===== MODEL SAVING =====")
print("Random Forest model saved successfully!")
print("Imputer saved successfully!")
print("Scaler saved successfully!")
print("Feature names saved successfully!")