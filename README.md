# 🏨 Hotel Booking Cancellation Prediction
### Deep Learning-Based Tabular Classification with Explainable AI

[![Python](https://img.shields.io/badge/python-3.x-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange.svg)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-Web_App-black.svg)](https://flask.palletsprojects.com/)

<div align="center">
  <img src="https://img.shields.io/badge/PR--AUC-TBD-lightgrey" alt="Best PR-AUC">
  <img src="https://img.shields.io/badge/Models-3-blue" alt="Models">
  <img src="https://img.shields.io/badge/Classes-2-purple" alt="Classes">
</div>

> **Status:** design stage. All values marked `TBD` will be filled from actual experiment logs.

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#️-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#️-technologies-used)
- [Contributors](#-contributors)

---

## 🎯 Overview

This project predicts whether a **hotel reservation will be canceled**, using data recorded no later than one day before arrival. It compares two deep learning models (**Feedforward Neural Network** and **TabNet**) against an **XGBoost** baseline, and serves predictions through a Flask web app with explanations.

### 🎓 Academic Context
- **Course**: Machine Learning (semester: TBD)
- **Institution**: University of Muhammadiyah Malang
- **Project Type**: TBD

### 🌟 Project Highlights
- Two deep learning models plus one baseline
- Time-based data split
- Leakage audit and ablation study
- Explainable AI (SHAP and TabNet feature masks)
- Process logs for every run

---

## 📊 Dataset

### Dataset Information
- **Source**: [Kaggle - Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original article**: [Antonio, Almeida & Nunes (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- **Total Rows**: 119,390 bookings
- **Columns**: 32 (including the target)
- **Coverage**: one city hotel and one resort hotel in Portugal, arrivals July 2015 to August 2017
- **Target**: `is_canceled` (0 = not canceled, 1 = canceled)

### Data Split (by arrival date)

| Split | Period | Rows | Cancellation Rate |
|-------|--------|------|-------------------|
| **Train** | Jul 2015 - Dec 2016 | TBD | TBD |
| **Validation** | Jan 2017 - Apr 2017 | TBD | TBD |
| **Test** | May 2017 - Aug 2017 | TBD | TBD |

### ⚖️ Class Imbalance Handling
Class weights are computed from the training split only, and compared against training without weights.

### 🚧 Feature Selection

| Decision | Columns |
|----------|---------|
| Removed (direct leakage) | `reservation_status`, `reservation_status_date` |
| Removed (may reflect later events) | `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, `country` |
| Removed (used for splitting) | `arrival_date_year` |
| Ablation only | `deposit_type`, `adr` |
| Used, then ablated | `total_of_special_requests`, `customer_type` |

Engineered features: `total_nights`, `total_guests`, `has_company`.

---

## 🏗️ Models Architecture

The settings below are starting points and will be tuned on the validation split.

### 1️⃣ Feedforward Neural Network (FNN)
```
Numeric features (scaled) + Categorical features (embeddings)
    ↓
Dense(256) → BatchNorm → ReLU → Dropout(0.3)
    ↓
Dense(128) → BatchNorm → ReLU → Dropout(0.3)
    ↓
Dense(64) → ReLU
    ↓
Dense(1, sigmoid)
```
- Optimizer: Adam
- Loss: Binary Cross-Entropy
- Early stopping on validation PR-AUC

---

### 2️⃣ TabNet
```
Tabular features
    ↓
Sequential decision steps (attention-based feature selection)
    ↓
Aggregated representation
    ↓
Binary output
```
- Categorical features use embeddings
- Built-in feature masks for interpretation
- Early stopping on validation PR-AUC

---

### 3️⃣ XGBoost (Baseline, not deep learning)
```
Encoded tabular features → Gradient-boosted trees → Cancellation probability
```
- One-hot encoding for categorical features
- Tuned with a budget comparable to the deep learning models

---

## 📊 Performance Comparison

### 🏆 Overall Comparison (test split)

| Model | PR-AUC | Accuracy | Precision | Recall | F1-Score | Training Time |
|-------|--------|----------|-----------|--------|----------|---------------|
| **FNN** | TBD | TBD | TBD | TBD | TBD | TBD |
| **TabNet** | TBD | TBD | TBD | TBD | TBD | TBD |
| **XGBoost** | TBD | TBD | TBD | TBD | TBD | TBD |

FNN and TabNet are reported as mean ± standard deviation over 3 seeds.

### 🧪 Experiments

| Code | Experiment |
|------|------------|
| E0 | Majority-class baseline |
| E1 | XGBoost without `deposit_type` and `adr` |
| E2 | FNN, same features |
| E3 | TabNet, same features |
| E4 | E1-E3 adding `deposit_type`, then `adr`, one at a time |
| E5 | E1-E3 without `total_of_special_requests` and `customer_type` |

---

## 🎨 Key Features
- **Booking input form** with validation and sample data
- **Cancellation probability** and risk label
- **Explanation chart** showing factors that raise or lower the risk
- **Model comparison page**
- **Responsive layout** for mobile screens

---

## 🚀 Installation

### Prerequisites
- Python 3 and pip
- GPU optional

### Step 1: Clone Repository
```bash
git clone <repository-url>
cd hotel-cancellation
```

### Step 2: Create Environment and Install
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
```

### Step 3: Add the Dataset
Download `hotel_bookings.csv` and place it in `data/raw/`.

---

## 💻 Usage

Run all commands from the project root.

```bash
python -m src.preprocessing
python -m src.train --model xgb
python -m src.train --model fnn
python -m src.train --model tabnet
python -m src.evaluate --split val    # choose model and threshold
python -m src.evaluate --split test   # run once, at the end
python -m src.explain
python -m pytest
python -m app.app
```

Ablation experiments (E4, E5) are configured through the feature lists in `src/config.py`.

### 📝 Process Logs
Each run writes a timestamped file to `logs/`, containing data shapes, features, seeds, hyperparameters, per-epoch scores, final metrics, and errors. Summaries are appended to `reports/metrics.csv`.

---

## 📈 Results & Analysis

_To be completed after the experiments._

- Confusion matrix per model: TBD
- Calibration curve and Brier score: TBD
- Error analysis by `hotel`, `lead_time`, and `market_segment`: TBD
- SHAP summary: TBD
- Ablation findings: TBD

### ⚠️ Limitations
- Data comes from only two hotels in Portugal.
- Data is recorded up to one day before arrival, so the model does not represent prediction at booking time.
- The test split covers May to August only.
- SHAP and feature masks describe model behavior, not the causes of cancellation.

---

## 🌐 Live Demo
Not deployed yet. Link: TBD

---

## 📁 Project Structure
```
hotel-cancellation/
├── data/
│   ├── raw/hotel_bookings.csv
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cek_preprocessing.ipynb
│   ├── 03_perbandingan_model.ipynb
│   └── 04_xai.ipynb
├── src/
│   ├── __init__.py
│   ├── logger.py
│   ├── config.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── model_xgb.py
│   ├── model_fnn.py
│   ├── model_tabnet.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explain.py
├── models/
├── logs/
├── reports/
│   ├── metrics.csv
│   └── figures/
├── app/
│   ├── __init__.py
│   ├── app.py
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html
│   │   └── compare.html
│   └── static/
│       ├── css/style.css
│       └── js/main.js
├── tests/test_predict.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
└── README.md
```

---

## 🛠️ Technologies Used
- **Deep Learning**: PyTorch, pytorch-tabnet
- **Machine Learning**: XGBoost, scikit-learn
- **Explainability**: SHAP
- **Web**: Flask, HTML, CSS, JavaScript
- **Data and Visualization**: Pandas, NumPy, Matplotlib

---

## 📈 Future Improvements
- Data snapshots taken at booking time
- Validation on other hotels
- Rolling time-based validation
- Probability calibration

---

## 📚 References
- Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.

---

## 👥 Contributors
- **Putera Farrel Elian** - Model development, web application, documentation

**Course Instructor / Assistant**: TBD

---

## 📝 License
TBD. Check the dataset license on its Kaggle page before redistributing the data.

---

## 📞 Contact
- **Repository**: TBD
- **Email**: TBD
- **GitHub**: TBD

---

## 📊 Quick Stats

| Metric | Value |
|--------|-------|
| 🎯 Best PR-AUC | TBD |
| 📦 Models Trained | TBD (planned: 3) |
| 🏷️ Classes | 2 |
| 📄 Total Rows | 119,390 |
| ⚡ Inference Time | TBD |

---

**Last Updated**: December 2026 | **Version**: 0.1.0 (design)
