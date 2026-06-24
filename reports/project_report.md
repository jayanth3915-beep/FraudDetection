# Fraud Detection in Financial Transactions — Project Report

## 1. Problem Statement

### 1.1 Background
Financial fraud is one of the most significant threats facing banks, fintech companies, and digital payment platforms worldwide. With the rapid growth of online transactions, fraudsters have developed increasingly sophisticated techniques to exploit vulnerabilities in payment systems.

Fraud detection involves identifying unauthorized or deceptive financial transactions in real-time or near-real-time. This project builds an end-to-end machine learning pipeline that analyzes financial transaction data to automatically detect and flag potentially fraudulent activities.

### 1.2 Business Objectives
- **Primary Goal**: Build ML models that accurately detect fraudulent transactions while minimizing false positives.
- **Secondary Goal**: Provide actionable business insights to help financial institutions strengthen their fraud prevention strategies.
- **Operational Goal**: Create a real-time detection simulation that demonstrates production-ready fraud scoring.

### 1.3 Why Fraud Detection Matters
| Impact Area | Consequence of Undetected Fraud |
|---|---|
| **Financial Loss** | Global fraud losses exceed $30 billion annually |
| **Customer Trust** | Fraud erodes confidence in financial institutions |
| **Regulatory Compliance** | Banks face penalties for inadequate fraud controls |
| **Operational Cost** | Manual investigation of false positives is expensive |
| **Reputation** | Data breaches and fraud events damage brand value |

---

## 2. Dataset Description

### 2.1 Overview
- **Source**: Synthetically generated dataset modeled after PaySim methodology
- **Size**: 200,000 transactions over a 30-day period
- **Fraud Rate**: ~1.3% (highly imbalanced — realistic for financial data)

### 2.2 Features

| Feature | Type | Description |
|---|---|---|
| transaction_id | String | Unique transaction identifier |
| timestamp | DateTime | Transaction date and time |
| customer_id | String | Customer identifier |
| merchant_id | String | Merchant/recipient identifier |
| amount | Float | Transaction amount in USD |
| transaction_type | Categorical | PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN |
| old_balance_origin | Float | Customer balance before transaction |
| new_balance_origin | Float | Customer balance after transaction |
| old_balance_dest | Float | Recipient balance before transaction |
| new_balance_dest | Float | Recipient balance after transaction |
| is_flagged | Integer | System-generated suspicious flag |
| **is_fraud** | **Integer** | **Target variable (1 = Fraud, 0 = Legitimate)** |

### 2.3 Class Distribution
The dataset is **highly imbalanced** with approximately 76:1 ratio of legitimate to fraudulent transactions. This mimics real-world financial data where fraud is rare but costly.

---

## 3. Methodology

### 3.1 Data Cleaning
1. **Missing Values**: Checked and handled (median imputation for numeric, mode for categorical)
2. **Duplicates**: Removed based on transaction_id uniqueness
3. **Outliers**: Detected using IQR method and capped (Winsorization)
4. **Consistency**: Validated balance arithmetic and data type integrity

### 3.2 Exploratory Data Analysis
Seven visualization categories were created:
- Transaction type distribution
- Fraud vs Non-Fraud comparison
- Correlation heatmap
- Feature distributions (histogram + boxplot)
- Time-based fraud trends (hourly and daily)
- Category-wise fraud analysis
- Amount deep-dive analysis

### 3.3 Feature Engineering
12 new features were engineered:
- **amount_log**: Log-transformed amount to handle skewness
- **balance_change_orig/dest**: Absolute balance changes
- **balance_error_orig/dest**: Mismatch between amount and balance delta
- **amount_ratio**: Amount as fraction of origin balance
- **hour_of_day, is_night**: Temporal indicators
- **day_of_week, is_weekend**: Day-based patterns
- **balance_orig_zero**: Account drain indicator
- **amount_balance_diff**: Amount vs balance change difference

Feature selection was performed using **Mutual Information** scores.

### 3.4 Machine Learning Models
Four classifiers were trained and compared:
1. **Logistic Regression** — Linear baseline with class weights
2. **Decision Tree** — Non-linear with max_depth=10
3. **Random Forest** — Ensemble of 200 trees with balanced class weights
4. **XGBoost** — Gradient boosting with scale_pos_weight adjustment

### 3.5 Class Imbalance Handling
- **SMOTE (Synthetic Minority Over-sampling Technique)** was applied to the training set
- Minority class was upsampled to 50% of majority class
- All models were retrained and compared before/after SMOTE

### 3.6 Anomaly Detection
Two unsupervised methods were implemented:
1. **Isolation Forest** — Random tree-based anomaly isolation
2. **Local Outlier Factor (LOF)** — Density-based local anomaly detection

---

## 4. Results

### 4.1 Supervised Models
All models showed significant improvement after SMOTE application:
- **Random Forest** and **XGBoost** consistently outperformed simpler models
- **Recall** improved substantially with SMOTE (critical for catching fraud)
- **Precision** showed moderate trade-off (more false positives, fewer missed fraud)

### 4.2 Key Findings
- **Recall is the primary metric** for fraud detection — missing fraud costs more than investigating false alarms
- **F1 Score** provides the best overall comparison metric
- **ROC-AUC** confirmed strong discriminative ability across all models
- Tree-based models captured non-linear fraud patterns more effectively

### 4.3 Anomaly Detection
- Supervised models outperformed unsupervised methods
- Isolation Forest showed reasonable precision but lower recall
- LOF captured local density anomalies but was sensitive to parameter tuning
- **Best approach**: Combine supervised + anomaly scores for robust detection

---

## 5. Real-Time Simulation
A FraudDetector class was built that:
- Accepts a single transaction record
- Performs on-the-fly feature engineering
- Returns fraud probability and risk classification
- Generates color-coded alerts (LOW/MEDIUM/HIGH/CRITICAL)

---

## 6. Dashboard
An interactive Plotly Dash dashboard was created featuring:
- KPI cards (Total Transactions, Fraud Cases, Fraud %, Avg Fraud Amount)
- Fraud trend over time (line chart)
- Transaction type distribution (donut chart)
- High-risk categories (horizontal bar chart)
- Hourly fraud heatmap
- Amount distribution comparison
- Real-time transaction checker

---

## 7. Conclusions
1. Machine learning can effectively detect financial fraud with high recall
2. Feature engineering (balance errors, amount ratios, temporal features) is critical
3. SMOTE significantly improves model sensitivity to fraud
4. Ensemble methods (Random Forest, XGBoost) are best suited for fraud detection
5. A multi-layered approach (supervised + anomaly detection + rules) provides the most robust protection

---

## 8. Technologies Used
- Python 3.9+
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-Learn, XGBoost
- Imbalanced-Learn (SMOTE)
- Plotly, Dash
