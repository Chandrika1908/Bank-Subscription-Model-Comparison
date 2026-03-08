import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample, shuffle

# ----------------------------------------
# Load Dataset
# ----------------------------------------

bank_df = pd.read_csv("bank.csv", sep=";")

bank_df.rename(columns={"y":"subscribed"}, inplace=True)

bank_df["subscribed"] = bank_df["subscribed"].map({"yes":1, "no":0})

print("Dataset Shape:", bank_df.shape)

# ----------------------------------------
# Handle Class Imbalance
# ----------------------------------------

bank_yes = bank_df[bank_df.subscribed == 1]
bank_no = bank_df[bank_df.subscribed == 0]

bank_yes_upsampled = resample(
    bank_yes,
    replace=True,
    n_samples=len(bank_no),
    random_state=42
)

new_bank_df = pd.concat([bank_no, bank_yes_upsampled])
new_bank_df = shuffle(new_bank_df).reset_index(drop=True)

# ----------------------------------------
# Feature Engineering
# ----------------------------------------

X_features = list(new_bank_df.columns)
X_features.remove("subscribed")

X = pd.get_dummies(new_bank_df[X_features], drop_first=True)

Y = new_bank_df["subscribed"]

# ----------------------------------------
# Train Test Split
# ----------------------------------------

train_X, test_X, train_y, test_y = train_test_split(
    X, Y, test_size=0.3, random_state=42
)

# ----------------------------------------
# Feature Scaling (Improves Logistic Regression)
# ----------------------------------------

scaler = StandardScaler()

train_X_scaled = scaler.fit_transform(train_X)
test_X_scaled = scaler.transform(test_X)

# ----------------------------------------
# 1️⃣ Simple Linear Regression
# ----------------------------------------

simple_lr = LinearRegression()

simple_lr.fit(train_X[["age"]], train_y)

simple_pred = simple_lr.predict(test_X[["age"]])

simple_pred_class = [1 if x > 0.5 else 0 for x in simple_pred]

# ----------------------------------------
# 2️⃣ Multiple Linear Regression
# ----------------------------------------

multi_lr = LinearRegression()

multi_lr.fit(train_X, train_y)

multi_pred = multi_lr.predict(test_X)

multi_pred_class = [1 if x > 0.5 else 0 for x in multi_pred]

# ----------------------------------------
# 3️⃣ Logistic Regression (Scaled Data)
# ----------------------------------------

log_model = LogisticRegression(max_iter=2000)

log_model.fit(train_X_scaled, train_y)

log_pred = log_model.predict(test_X_scaled)

log_probs = log_model.predict_proba(test_X_scaled)[:,1]

# ----------------------------------------
# Evaluation Function
# ----------------------------------------

def evaluate_model(name, y_true, y_pred, prob=None):

    print(f"\n{name} Results")

    acc = accuracy_score(y_true, y_pred)
    print("Accuracy:", round(acc,3))

    print("\nClassification Report")
    print(classification_report(y_true, y_pred))

    cm = confusion_matrix(y_true, y_pred)

    sns.heatmap(cm,
                annot=True,
                fmt="d",
                xticklabels=["Not Subscribed","Subscribed"],
                yticklabels=["Not Subscribed","Subscribed"])

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.show()

    if prob is not None:
        auc = roc_auc_score(y_true, prob)
        print("AUC Score:", round(auc,3))
        return acc, auc

    return acc, None


# ----------------------------------------
# Evaluate Models
# ----------------------------------------

slr_acc, slr_auc = evaluate_model(
    "Simple Linear Regression",
    test_y,
    simple_pred_class,
    simple_pred
)

mlr_acc, mlr_auc = evaluate_model(
    "Multiple Linear Regression",
    test_y,
    multi_pred_class,
    multi_pred
)

log_acc, log_auc = evaluate_model(
    "Logistic Regression",
    test_y,
    log_pred,
    log_probs
)

# ----------------------------------------
# ROC Curve (Logistic Regression)
# ----------------------------------------

# ----------------------------------------
# ROC Curves for All Models
# ----------------------------------------

# Compute probabilities/scores

slr_probs = simple_pred
mlr_probs = multi_pred
log_probs = log_model.predict_proba(test_X_scaled)[:,1]

# Compute ROC curves

slr_fpr, slr_tpr, _ = roc_curve(test_y, slr_probs)
mlr_fpr, mlr_tpr, _ = roc_curve(test_y, mlr_probs)
log_fpr, log_tpr, _ = roc_curve(test_y, log_probs)

# Compute AUC

slr_auc = roc_auc_score(test_y, slr_probs)
mlr_auc = roc_auc_score(test_y, mlr_probs)
log_auc = roc_auc_score(test_y, log_probs)

# Plot ROC curves

plt.figure(figsize=(8,6))

plt.plot(slr_fpr, slr_tpr,
         label=f"Simple Linear Regression (AUC = {slr_auc:.2f})")

plt.plot(mlr_fpr, mlr_tpr,
         label=f"Multiple Linear Regression (AUC = {mlr_auc:.2f})")

plt.plot(log_fpr, log_tpr,
         label=f"Logistic Regression (AUC = {log_auc:.2f})")

# Random classifier line

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()

plt.show()
# ----------------------------------------
# Model Comparison Chart
# ----------------------------------------

models = ["Simple LR", "Multiple LR", "Logistic"]
accuracy_scores = [slr_acc, mlr_acc, log_acc]

plt.figure(figsize=(6,5))

sns.barplot(x=models, y=accuracy_scores)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.show()