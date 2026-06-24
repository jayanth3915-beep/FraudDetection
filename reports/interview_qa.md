# Interview Questions & Answers — Fraud Detection

## Technical Interview Preparation

---

### Q1: What is the fraud detection problem, and why is it a classification task?

**Answer**: Fraud detection is the process of identifying unauthorized or deceptive financial transactions. It's fundamentally a **binary classification** problem where we predict whether a transaction is fraudulent (1) or legitimate (0).

The challenge lies in the extreme class imbalance — typically only 0.1-2% of transactions are fraudulent. This makes it different from balanced classification tasks because:
- Standard accuracy is misleading (a model predicting "not fraud" always gets 98%+ accuracy)
- False negatives (missed fraud) have far higher business cost than false positives (false alarms)
- The model must be optimized for **recall** (catching actual fraud) rather than overall accuracy

---

### Q2: How did you handle class imbalance in your project?

**Answer**: I used a multi-pronged approach:

1. **SMOTE (Synthetic Minority Over-sampling Technique)**: Generated synthetic fraud examples by interpolating between existing fraud samples in feature space. I set the sampling strategy to 0.5, upsampling fraud to 50% of the majority class.

2. **Class weights**: Set `class_weight="balanced"` in Logistic Regression, Decision Tree, and Random Forest, which adjusts the loss function to penalize misclassifying fraud more heavily.

3. **XGBoost scale_pos_weight**: Set to approximately 1/fraud_rate (~75) to tell XGBoost to give more importance to the minority class.

4. **Evaluated both**: I trained all models before and after SMOTE to quantify the improvement. SMOTE improved recall by 20-40% while maintaining acceptable precision.

---

### Q3: Why is Recall more important than Accuracy in fraud detection?

**Answer**: In fraud detection:
- **Accuracy** can be deceptively high. With 1.3% fraud rate, predicting "not fraud" for everything gives 98.7% accuracy but catches zero fraud.
- **Recall** measures "of all actual fraud, how many did we detect?" A recall of 0.80 means 20% of fraud goes undetected — each missed fraud is a direct financial loss.
- **Precision** matters too but is secondary. A false positive (flagging a legitimate transaction) causes temporary customer inconvenience, while a false negative (missing fraud) causes actual financial loss.
- The **business cost** formula: `Cost = FN × avg_fraud_amount + FP × investigation_cost`. Since avg_fraud_amount >> investigation_cost, minimizing FN (maximizing recall) is the priority.

---

### Q4: Explain the difference between Isolation Forest and supervised models.

**Answer**: 

**Supervised Models (Random Forest, XGBoost)**:
- Require labeled training data (is_fraud column)
- Learn specific patterns that distinguish fraud from legitimate
- Generally achieve higher accuracy when good labels are available
- Can overfit to historical fraud patterns

**Isolation Forest (Unsupervised)**:
- Does NOT require labels — detects anomalies purely based on data distribution
- Works by randomly partitioning data; anomalies are isolated in fewer partitions
- Useful when labeled data is unavailable or incomplete
- Can detect novel fraud patterns that supervised models haven't seen
- Typically lower precision but can catch zero-day fraud

**Best approach**: Use supervised models as the primary detector and Isolation Forest as a secondary layer to catch novel anomalies.

---

### Q5: What features did you engineer and why?

**Answer**: I created 12 features targeting known fraud patterns:

1. **amount_log**: Reduces right-skewness of transaction amounts for better model performance.
2. **balance_change_orig/dest**: Quantifies actual fund movement — fraudsters manipulate amounts but leave balance traces.
3. **balance_error_orig/dest**: Measures mismatch between stated amount and actual balance change. Fraud often involves manipulated records where these don't match.
4. **amount_ratio**: Amount / old_balance. When this is near 1.0, it means the transaction drains the account — a strong fraud indicator.
5. **hour_of_day, is_night**: Temporal features. Fraud clusters during late-night hours when monitoring is reduced.
6. **balance_orig_zero**: Binary flag for drained accounts — a hallmark of fraudulent transfers.
7. **amount_balance_diff**: Another perspective on balance manipulation.

These features improved F1 score by ~25% compared to using only raw features.

---

### Q6: How does SMOTE work internally?

**Answer**: SMOTE (Synthetic Minority Over-sampling Technique):

1. For each minority class (fraud) sample, find its K nearest neighbors (k=5 by default) in feature space.
2. Randomly select one of those K neighbors.
3. Generate a new synthetic sample by interpolating between the original sample and the selected neighbor:
   `new_sample = original + random(0,1) × (neighbor - original)`
4. Repeat until the desired minority class count is reached.

**Advantages over random oversampling**:
- Creates new, unique synthetic examples rather than duplicating existing ones
- Reduces overfitting risk
- Expands the decision boundary for the minority class

**Limitations**:
- Can create noisy samples if minority examples overlap with majority class
- Sensitive to the choice of K neighbors
- Should only be applied to the **training set**, never the test set

---

### Q7: What is the ROC-AUC score, and how do you interpret it?

**Answer**: ROC-AUC (Receiver Operating Characteristic — Area Under Curve):

- **ROC Curve**: Plots True Positive Rate (Recall) vs. False Positive Rate at every possible classification threshold.
- **AUC**: Area under this curve. Ranges from 0 to 1.
  - **1.0**: Perfect classifier
  - **0.5**: Random guessing (diagonal line)
  - **< 0.5**: Worse than random

**Interpretation**: An AUC of 0.95 means there's a 95% probability that the model ranks a randomly chosen fraud transaction higher than a randomly chosen legitimate transaction.

**Why it matters for fraud**: Unlike accuracy, AUC is threshold-independent and robust to class imbalance. It tells us about the model's overall discriminative ability.

---

### Q8: How would you deploy this model in production?

**Answer**: A production fraud detection system would include:

1. **Model Serving**: Deploy the trained model as a REST API (Flask/FastAPI) behind a load balancer. Target <100ms inference latency.

2. **Real-Time Pipeline**: 
   - Transaction arrives → Feature engineering → Model scoring → Risk classification
   - Use message queues (Kafka) for async processing of high-volume transactions.

3. **Decision Engine**:
   - LOW risk → Auto-approve
   - MEDIUM → Approve with enhanced monitoring
   - HIGH → Hold for manual review
   - CRITICAL → Block and alert fraud team

4. **Monitoring**:
   - Track model performance metrics daily (precision, recall drift)
   - Monitor for data drift and concept drift
   - A/B test model updates before full deployment

5. **Retraining**:
   - Schedule monthly retraining with new labeled data
   - Update SMOTE parameters as fraud patterns evolve

---

### Q9: What is the Confusion Matrix, and what do TP, TN, FP, FN mean in fraud context?

**Answer**:

| | Predicted: Legitimate | Predicted: Fraud |
|---|---|---|
| **Actual: Legitimate** | True Negative (TN) ✅ | False Positive (FP) ⚠️ |
| **Actual: Fraud** | False Negative (FN) 🚨 | True Positive (TP) ✅ |

In fraud detection context:
- **TP (True Positive)**: Correctly caught a fraud → 🎯 Great!
- **TN (True Negative)**: Correctly cleared a legitimate transaction → Normal
- **FP (False Positive)**: Flagged a legitimate transaction as fraud → Customer inconvenience, investigation cost
- **FN (False Negative)**: **MISSED a real fraud** → Financial loss, the worst outcome

**Key formula connections**:
- Precision = TP / (TP + FP) → "Of all fraud flags, how many were correct?"
- Recall = TP / (TP + FN) → "Of all actual fraud, how many did we catch?"

---

### Q10: Why Random Forest often outperforms Logistic Regression for fraud?

**Answer**: 

1. **Non-linearity**: Fraud patterns are inherently non-linear. A $200 payment is normal, but a $200,000 TRANSFER at 3 AM draining an account is fraud. Random Forest captures these complex feature interactions naturally, while LR assumes linear decision boundaries.

2. **Feature interactions**: Random Forest automatically considers feature combinations (e.g., amount × transaction_type × hour) without explicit feature engineering.

3. **Robustness to outliers**: Tree-based splits are rank-based, making RF robust to extreme values common in fraud amounts.

4. **Ensemble benefit**: Averaging predictions from 200+ trees reduces variance and overfitting risk.

5. **However**: Logistic Regression has advantages in **interpretability** (coefficients explain contribution of each feature) and **speed** (much faster inference), making it valuable for regulatory requirements.

---

### Q11: What are the ethical considerations in fraud detection?

**Answer**:
1. **Bias**: Models trained on historical data may encode biases against certain demographics, geographic regions, or account types. Regular fairness audits are essential.
2. **Explainability**: Customers have a right to understand why their transaction was blocked. SHAP values or LIME can provide feature-level explanations.
3. **Privacy**: Transaction data is highly sensitive. Ensure GDPR/data protection compliance in model training and deployment.
4. **False positives impact**: Repeatedly blocking legitimate customers (especially from underserved communities) can cause real harm and financial exclusion.

---

### Q12: How does XGBoost handle class imbalance differently from Random Forest?

**Answer**:
- **Random Forest**: Uses `class_weight="balanced"` which adjusts sample weights proportionally to class frequency. Internally modifies the Gini impurity calculation.
- **XGBoost**: Uses `scale_pos_weight` parameter that directly weights the positive class loss function. Set to `n_negative / n_positive` (~75 for 1.3% fraud). This makes the gradient updates for misclassified fraud samples much larger.

Additionally, XGBoost's boosting framework inherently focuses on hard-to-classify examples (including rare fraud), as each subsequent tree targets the residual errors from previous trees.

---

### Q13: What is feature selection, and which method did you use?

**Answer**: Feature selection is choosing the most relevant features to improve model performance and reduce overfitting.

I used **Mutual Information (MI)** scoring:
- MI measures the statistical dependency between each feature and the target variable
- MI = 0 means completely independent (useless feature)
- Higher MI = more predictive power for fraud detection
- Unlike correlation, MI captures non-linear relationships
- Selected the top 15 features ranked by MI score

---

### Q14: How would you handle concept drift in a production fraud system?

**Answer**: Concept drift occurs when fraud patterns change over time (e.g., new scam techniques emerge).

**Detection**:
- Monitor model precision/recall weekly using labeled feedback from investigators
- Track feature distribution shifts using statistical tests (KS test, PSI)
- Compare incoming data statistics against training data baselines

**Mitigation**:
- Retrain models on a sliding window of recent data (e.g., last 6 months)
- Implement online learning for incremental model updates
- Maintain a champion-challenger framework to A/B test new models
- Use anomaly detection as a drift-agnostic backup layer

---

### Q15: Explain the trade-off between Precision and Recall in fraud detection.

**Answer**: This is a fundamental trade-off controlled by the classification threshold:

- **Lower threshold (e.g., 0.3)**: More transactions flagged as fraud → Higher recall (catch more fraud) but lower precision (more false alarms)
- **Higher threshold (e.g., 0.8)**: Fewer flags → Higher precision but lower recall (miss more fraud)

**Business decision**: Where to set the threshold depends on:
- Cost of missing fraud (FN) vs cost of investigating false alarms (FP)
- Available investigation resources
- Customer tolerance for blocked transactions
- Regulatory requirements

**Typical bank approach**: Set threshold to achieve ≥85% recall, accept the resulting precision, and staff investigation teams accordingly.
