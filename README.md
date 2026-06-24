# 🛡️ Fraud Detection in Financial Transactions

> **End-to-End Dynamic Data Analytics & Machine Learning Pipeline**

## 📋 Project Overview

A robust, enterprise-grade fraud detection system capable of analyzing massive financial transaction datasets. This project leverages supervised machine learning, anomaly detection, and interactive dashboarding to detect fraudulent activities. Built as a comprehensive data science portfolio project, it demonstrates the complete lifecycle from automated data cleaning and dynamic feature engineering through to model deployment simulation.

---

## 🎯 Key Features

- **End-to-End Dynamic Pipeline**: Automatically adapts to **any CSV dataset** (e.g., Kaggle `creditcard.csv` or synthetic data) using intelligent regex-based column mapping.
- **Graceful Feature Engineering**: Handles missing optional columns seamlessly (e.g., if transaction types or temporal features are missing, the pipeline gracefully skips them without crashing).
- **4 Classification Models**: Logistic Regression, Decision Tree, Random Forest, XGBoost.
- **Class Imbalance Handling**: Utilizes **SMOTE** (Synthetic Minority Over-sampling Technique) to combat extreme data imbalances often seen in fraud detection (e.g., 99.8% legitimate vs 0.17% fraud).
- **Anomaly Detection**: Unsupervised detection using Isolation Forest and Local Outlier Factor (LOF).
- **Interactive Dashboard**: A highly polished, dark-themed **Plotly Dash analytics dashboard** with interactive charts, zoom features, and a Real-Time Scoring form hooked directly into the trained ML models.
- **One-Command Execution**: Execute the entire pipeline and launch the dashboard sequentially using a single `run.py` script.

---

## 📁 Project Structure

```
Fraud detection/
├── data/
│   └── creditcard.csv                 # Your custom dataset goes here
├── src/
│   ├── config.py                      # Configuration & state management
│   ├── column_mapper.py               # Dynamic column detection & mapping
│   ├── data_loader.py                 # Data loading & exploration
│   ├── data_cleaning.py               # Missing values, outliers, & duplicates
│   ├── eda.py                         # Exploratory Data Analysis & visual plots
│   ├── feature_engineering.py         # Temporal, categorical, & numerical features
│   ├── models.py                      # ML model training & SMOTE balancing
│   ├── evaluation.py                  # Model evaluation (ROC, F1, Confusion Matrices)
│   ├── anomaly_detection.py           # Unsupervised anomaly detection
│   └── realtime_simulator.py          # Real-time ML prediction engine
├── dashboard/
│   └── app.py                         # Plotly Dash interactive dashboard
├── plots/                             # Auto-generated PNG visualizations
├── saved_models/                      # Trained model serialized objects (.joblib)
├── reports/
│   ├── project_report.md              # Full technical methodology
│   ├── business_insights.md           # 12 actionable fraud insights
│   ├── resume_description.md          # Resume-ready bullet points
│   └── interview_qa.md                # 15 detailed interview Q&A
├── run.py                             # Single command master orchestrator
├── main.py                            # Pipeline core execution script
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Installation

```bash
# Clone or navigate to the project directory
cd "Fraud detection"

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline & Dashboard

You can run the complete project using the new `run.py` wrapper, which will train all models and immediately boot the dashboard on port `8051`.

```bash
# Run on any custom dataset!
python run.py --data data/creditcard.csv
```

**What this single command does:**
1. Loads the dataset and intelligently maps required columns.
2. Cleans the data (handles outliers, drops duplicates).
3. Engineers features (log transforms, timestamp parsing).
4. Trains 4 Machine Learning models (before and after SMOTE balancing).
5. Evaluates models and saves all interactive plots to the `plots/` directory.
6. Starts the Plotly Dash server at **http://localhost:8051**.

*(Optional): To skip time-consuming steps like EDA plotting and Anomaly detection:*
```bash
python run.py --data data/creditcard.csv --no-eda --no-anomaly
```

---

## 📊 Dashboard Visualizations

Once the pipeline finishes, the dashboard spins up providing interactive visual exploration of the dataset you just processed:

| Plot | Description |
|------|-------------|
| **Fraud Trend Over Time** | Line chart showing daily counts of total vs fraudulent transactions. |
| **Transaction Type Distribution** | Donut chart breaking down standard transaction categories. |
| **High-Risk Categories** | Bar chart detailing exactly which categories carry the highest fraud rates. |
| **Hourly Fraud Heatmap** | Matrix grid displaying the heaviest hours/days for fraud activity. |
| **Amount Distribution** | Overlay histogram (Log Scale) directly comparing Legitimate vs Fraud distributions. |

*Note: All charts are fully dynamic. If your dataset lacks a specific feature (like transaction types), the dashboard gracefully adapts the layout so charts remain proportionate and clean.*

---

## 🤖 Models & Best Performance

The pipeline generates performance tables testing baseline models against SMOTE-balanced models.

**Typical Best Model Profile (on Kaggle Credit Card dataset):**
- **Model**: Random Forest (with SMOTE)
- **Recall**: 80%+ (Crucial for catching the majority of true fraud)
- **F1 Score**: ~0.74 (Excellent balance of Precision & Recall)
- **ROC-AUC**: 0.97+

*All model `.joblib` files are automatically saved to `saved_models/`.*

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| **Language** | Python 3.9+ |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly, Dash |
| **Machine Learning** | Scikit-Learn, XGBoost |
| **Imbalance Handling** | Imbalanced-Learn (SMOTE) |
| **Web Application** | Plotly Dash, Dash Bootstrap Components |
| **Serialization** | Joblib |

---

## 📝 Reports & Documentation

Check the `reports/` folder for comprehensive documentation crafted for presentations and technical interviews:
- **[Project Report](reports/project_report.md)** — Full technical methodology and results breakdown.
- **[Business Insights](reports/business_insights.md)** — Actionable recommendations to mitigate fraud.
- **[Resume Description](reports/resume_description.md)** — Portfolio-ready bullet points to add to your CV.
- **[Interview Q&A](reports/interview_qa.md)** — 15 rigorous technical interview questions and answers.

---

## 👤 Author

**Jayanth**
*Data Analyst & Machine Learning Engineer*

## 📄 License
This project is for educational and portfolio demonstration purposes.
