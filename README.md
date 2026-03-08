📊 **Model Comparison: SLR vs MLR vs Logistic Regression**

🔍 **Overview**

This project compares three machine learning algorithms to predict whether a customer will subscribe to a bank term deposit.

The algorithms compared are:

Simple Linear Regression (SLR)  
Multiple Linear Regression (MLR)  
Logistic Regression  

The goal is to evaluate how regression-based models and classification models perform on a binary prediction task.

This is an academic machine learning project focusing on model comparison, evaluation metrics, and classification performance.

---

📁 **Dataset**

The dataset contains customer information collected during a bank marketing campaign.

Features include:

age – Customer age  
job – Job type  
marital – Marital status  
education – Education level  
balance – Account balance  
housing – Housing loan status  
loan – Personal loan status  
contact – Communication type  
campaign – Number of contacts during marketing campaign  

Target variable

subscribed

Values

yes → Customer subscribed  
no → Customer did not subscribe

The dataset contains class imbalance where non-subscribers significantly outnumber subscribers.

---

🧠 **Methodology**

The following machine learning workflow was applied:

Data preprocessing  
Handling class imbalance using upsampling  
One-hot encoding of categorical variables  
Train–test split (70% training, 30% testing)  
Model training and evaluation  

Three models were trained and compared.

---

📊 **Models Used**

**1️⃣ Simple Linear Regression**

Uses a single predictor variable.

subscribed = β₀ + β₁(age)

This model serves as a simple baseline model.

---

**2️⃣ Multiple Linear Regression**

Uses all available predictor variables.

subscribed = β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ

This model evaluates how multiple customer attributes influence subscription.

---

**3️⃣ Logistic Regression**

Logistic regression models the probability of customer subscription.

P(Y=1) = 1 / (1 + e^-(β₀ + β₁X₁ + β₂X₂ + ... + βₙXₙ))

The sigmoid function converts the linear combination of predictors into probabilities between 0 and 1.

---

🔍 **Model Diagnostics**

The models were evaluated using several performance metrics.

📊 **Confusion Matrix**

Compares actual vs predicted classifications.

| | Predicted Yes | Predicted No |
|---|---|---|
| Actual Yes | True Positive | False Negative |
| Actual No | False Positive | True Negative |

---

📈 **Classification Metrics**

Accuracy  
Precision  
Recall  
F1 Score  

These metrics evaluate how well the models detect subscribers.

---

📉 **ROC Curve**

The Receiver Operating Characteristic (ROC) curve plots:

True Positive Rate  
False Positive Rate  

ROC curves were plotted for all three models.

---

📊 **AUC Score**

Area Under the ROC Curve (AUC) measures the ability of a model to distinguish between classes.

Higher AUC indicates better classification performance.

---

📌 **Results**

Logistic Regression achieved the best performance because it is designed for binary classification problems.

Multiple Linear Regression performed better than Simple Linear Regression due to the use of multiple predictors.

Simple Linear Regression showed the lowest predictive performance.

---

⚠️ **Limitations**

Linear regression models are not ideal for classification tasks.

Model performance depends on feature quality.

Upsampling may introduce duplicated observations.

---

🔮 **Future Work**

Apply feature selection techniques  
Experiment with advanced classification algorithms such as Random Forest and Gradient Boosting  
Perform hyperparameter tuning  
Deploy the model using Streamlit

---

🛠 **Tools Used**

Python  
Pandas  
NumPy  
Matplotlib  
Seaborn  
Scikit-learn

---

🧾 **Final Note**

This project demonstrates a complete machine learning workflow including data preprocessing, class imbalance handling, model training, and evaluation.

The study highlights the importance of selecting appropriate algorithms for classification tasks.