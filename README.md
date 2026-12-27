# 🏨 Hotel Booking Cancellation Prediction
### Deep Learning-Based Tabular Classification with Explainable AI

[![Railway App](https://img.shields.io/badge/Deploy-Railway-0B0D0E?logo=railway&logoColor=white)](https://github.com/FarrelElian/hotel-cancelled-prediction)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![Best Test PR-AUC](https://img.shields.io/badge/Best%20Test%20PR--AUC-0.7698%20XGBoost-brightgreen)
![Models](https://img.shields.io/badge/Models-3%20%2B%20Baseline-blue)
![Classes](https://img.shields.io/badge/Classes-2-purple)
![Dataset Size](https://img.shields.io/badge/Dataset-119208%20Rows-teal)

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Models Architecture](#️-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Error & Subgroup Analysis](#-detailed-error--subgroup-analysis)
- [Explainable AI (SHAP)](#-explainable-ai-shap)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#️-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

This project implements a **Hotel Booking Cancellation Prediction System** using deep learning and gradient boosting techniques on tabular reservation data recorded no later than one day before arrival. The system compares two deep learning architectures (**Feedforward Neural Network (FNN)** and **TabNet**) against an **XGBoost** baseline and a majority-class dummy baseline, served through an interactive **Flask** web dashboard with **SHAP** explainability.

### 🎓 Academic Context
- **Course**: Machine Learning
- **Institution**: University of Muhammadiyah Malang
- **Project Type**: Final Assignment (UAP)

### 🌟 Project Highlights
- Two deep learning tabular models (**FNN**, **TabNet**) plus **XGBoost** baseline and majority-class baseline
- Strict **time-based data split** (no shuffling) to prevent temporal leakage
- Comprehensive **leakage audit**, **preprocessing pipeline**, and **feature ablation study** (6 configurations)
- **Explainable AI (XAI)** using SHAP global importance, summary plots, and per-reservation risk factors
- Dual-mode Flask dashboard (**Mode Operator** & **Mode Analis**) with **Dark Mode** support
- Process logging for every preprocessing, training, evaluation, and explainability run

---

## 📊 Dataset

### Dataset Information
- **Source**: [Kaggle - Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original Article**: [Antonio, Almeida & Nunes (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- **Raw Dataset**: 119,390 rows, 32 columns
- **Cleaned Dataset**: **119,208 rows** (182 rows removed)
- **Coverage**: One City Hotel and one Resort Hotel in Portugal, arrivals July 2015 – August 2017
- **Target**: `is_canceled` (`0` = not canceled, `1` = canceled)

### Preprocessing Summary (Before vs After)

| Aspect | Before Preprocessing | After Preprocessing | Notes |
|--------|---------------------|---------------------|-------|
| **Rows** | 119,390 rows | **119,208 rows** | Removed 180 zero-guest rows and 2 rows with `adr < 0` or `adr > 1000` |
| **Missing `children`** | Contains `NaN` | Filled with **`0`** (int) | Avoids dropping valid records |
| **Missing `agent` / `company`** | `NULL` / empty | Mapped to **`"None"`** | Represents bookings without an agent or company |
| **Duplicate Rows** | 31,980 detected | **Retained** | Logged only; may reflect legitimate identical/group bookings |
| **Model Features (`main`)** | 32 raw columns | **24 features** | 15 numeric + 9 categorical (excludes `deposit_type` and `adr`) |
| **Excluded Columns** | 8 columns present | **Removed** | Anti-leakage / split-only columns listed below |
| **Engineered Features** | None | **+3 features** | `total_nights`, `total_guests`, `has_company` (+ `arrival_date` for splitting) |
| **Numeric Scaling** | Raw scales | **`StandardScaler`** | Fit **only on training split** to prevent data leakage |
| **Categorical Encoding** | Raw text / IDs | **Integer index** (`min_freq=100`) | Rare/unseen values mapped to `0` (`Other`); one-hot encoded for XGBoost |

### Feature Selection & Leakage Audit

| Decision | Columns |
|----------|---------|
| **Removed (direct leakage)** | `reservation_status`, `reservation_status_date` |
| **Removed (may reflect post-booking events)** | `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `required_car_parking_spaces`, `country` |
| **Removed (used only for splitting)** | `arrival_date_year` |
| **Ablation only** | `deposit_type`, `adr` |
| **Included in `main`, tested via ablation** | `total_of_special_requests`, `customer_type` |

### Time-Based Data Split (by Arrival Date)

| Split | Date Range | Rows | Share | Cancellation Rate |
|-------|------------|------|-------|-------------------|
| **Train** | 2015-07-01 – 2016-12-31 | 78,589 | 65.93% | 36.22% |
| **Validation** | 2017-01-01 – 2017-04-30 | 18,442 | 15.47% | 36.53% |
| **Test** | 2017-05-01 – 2017-08-31 | 22,177 | 18.60% | 40.57% |
| **Total** | 2015-07-01 – 2017-08-31 | **119,208** | **100.0%** | — |

### 📈 Data Split Visualization
```
Train (65.9%)       █████████████████████████████████  78,589 rows (36.22% canceled)
Validation (15.5%)  ████████                           18,442 rows (36.53% canceled)
Test (18.6%)        █████████                          22,177 rows (40.57% canceled)
```

### ⚖️ Class Imbalance Handling
- Primary evaluation metric uses **PR-AUC** (Precision-Recall Area Under Curve) and **Brier Score** for probability calibration.
- Decision thresholds are tuned on the **validation** split only, never on the test split.
- Class distribution across splits is moderately imbalanced (~36%–41% canceled), evaluated against a majority-class dummy baseline (PR-AUC `0.3653`, Accuracy `0.6347`, Brier `0.2319` on `val`).

---

## 🏗️ Models Architecture

All three models were tuned with **10-trial Random Search** on the validation split (`val_pr_auc`) and trained across **3 random seeds (42, 43, 44)**.

### 1️⃣ Feedforward Neural Network (FNN)
```
Numeric features (StandardScaler) + Categorical features (Embeddings)
    ↓
Linear(128) → BatchNorm → ReLU → Dropout(0.373)
    ↓
Linear(64) → BatchNorm → ReLU → Dropout(0.373)
    ↓
Linear(1, sigmoid)
```
- **Best Random Search Trial**: Trial 8 (`val_pr_auc = 0.7946`)
- **Best Hyperparameters**: `hidden = [128, 64]`, `dropout = 0.373`, `lr = 0.00156`, `weight_decay = 0.0008`, `batch_size = 256`
- **Optimizer**: Adam | **Loss**: Binary Cross-Entropy | **Early Stopping**: Validation PR-AUC
- **Seed-42 Threshold**: `36.1%` (3-seed mean: `33.62%`)

---

### 2️⃣ TabNet
```
Tabular features (Numeric + Categorical Embeddings)
    ↓
Sequential Decision Steps (Attentive Feature Selection, n_steps=6)
    ↓
Aggregated Representation (n_d=8)
    ↓
Binary Output
```
- **Best Random Search Trial**: Trial 6 (`val_pr_auc = 0.7921`)
- **Best Hyperparameters**: `n_d = 8`, `n_steps = 6`, `gamma = 1.284`, `lambda_sparse = 0.00087`, `lr = 0.025`
- **Key Feature**: Built-in attention masks for step-wise feature importance
- **Seed-42 Threshold**: `28.4%` (3-seed mean: `42.19%`)

---

### 3️⃣ XGBoost (Gradient Boosting Baseline)
```
One-hot encoded tabular features → Gradient-Boosted Decision Trees → Cancellation probability
```
- **Best Random Search Trial**: Trial 9 (`val_pr_auc = 0.7977`)
- **Best Hyperparameters**: `max_depth = 9`, `learning_rate = 0.121`, `subsample = 0.88`, `colsample_bytree = 0.656`, `min_child_weight = 4`, `reg_lambda = 12.041`
- **Categorical Handling**: Dense one-hot encoding via `Preprocessor.to_matrix()`
- **Seed-42 Threshold**: `25.8%` (3-seed mean: `26.30%`)

---

## 📊 Performance Comparison

All metrics below are **mean ± standard deviation across 3 seeds (42, 43, 44)** on the `main` feature set (24 features).

### 🏆 Validation Split (`val`, 18,442 rows)

| Model | PR-AUC ↑ | ROC-AUC ↑ | F1 ↑ | Recall ↑ | Precision ↑ | Accuracy ↑ | Brier ↓ |
|-------|----------|-----------|------|----------|-------------|------------|---------|
| **XGBoost** | **0.7953 ± 0.0025** | **0.8525 ± 0.0019** | **0.7070 ± 0.0062** | **0.7714 ± 0.0312** | 0.6540 ± 0.0297 | 0.7663 ± 0.0148 | **0.1491 ± 0.0006** |
| **TabNet** | 0.7922 ± 0.0047 | 0.8420 ± 0.0058 | 0.6975 ± 0.0108 | 0.7587 ± 0.0108 | 0.6460 ± 0.0264 | 0.7594 ± 0.0156 | 0.1614 ± 0.0198 |
| **FNN** | 0.7890 ± 0.0065 | 0.8368 ± 0.0052 | 0.6872 ± 0.0050 | 0.7013 ± 0.0530 | **0.6774 ± 0.0370** | **0.7671 ± 0.0121** | 0.1515 ± 0.0023 |
| **Dummy Baseline** | 0.3653 | — | — | — | — | 0.6347 | 0.2319 |

### 🏆 Test Split (`test`, 22,177 rows)

| Model | PR-AUC ↑ | ROC-AUC ↑ | F1 ↑ | Recall ↑ | Precision ↑ | Accuracy ↑ | Brier ↓ |
|-------|----------|-----------|------|----------|-------------|------------|---------|
| **XGBoost** | **0.7698 ± 0.0019** | **0.8104 ± 0.0005** | **0.6770 ± 0.0078** | 0.7082 ± 0.0377 | 0.6499 ± 0.0184 | 0.7261 ± 0.0052 | 0.1775 ± 0.0005 |
| **TabNet** | 0.7672 ± 0.0076 | 0.8009 ± 0.0061 | 0.6740 ± 0.0087 | **0.7330 ± 0.0191** | 0.6241 ± 0.0132 | 0.7124 ± 0.0092 | 0.1857 ± 0.0166 |
| **FNN** | 0.7649 ± 0.0031 | 0.7998 ± 0.0022 | 0.6662 ± 0.0116 | 0.6616 ± 0.0507 | **0.6740 ± 0.0287** | **0.7315 ± 0.0071** | **0.1771 ± 0.0003** |

### 📈 Test PR-AUC Visualization
```
XGBoost  ████████████████████████████████████████  0.7698
TabNet   ███████████████████████████████████████   0.7672
FNN      ███████████████████████████████████████   0.7649
```

### 🧪 Feature Ablation Study (`val` Mean PR-AUC)

| Feature Set | # Features | Description | FNN | TabNet | XGBoost |
|-------------|------------|-------------|-----|--------|---------|
| `plus_deposit` | 25 | `main` + `deposit_type` | **0.8186** | **0.8122** | **0.8239** |
| `plus_adr` | 25 | `main` + `adr` | 0.7895 | 0.7915 | 0.7943 |
| `main` | 24 | Default leakage-audited feature set | 0.7890 | 0.7922 | 0.7953 |
| `no_requests` | 23 | `main` without `total_of_special_requests` | 0.7506 | 0.7568 | 0.7620 |
| `no_customer_type` | 23 | `main` without `customer_type` | 0.7092 | 0.7003 | 0.7149 |
| `reduced` | 22 | `main` without both features above | 0.6104 | 0.6225 | 0.6280 |

> **Key Insight**: Removing `total_of_special_requests` and `customer_type` (`reduced`) drops PR-AUC drastically by ~0.17–0.18 across all models, confirming they carry critical predictive signal. Adding `deposit_type` boosts PR-AUC by ~0.02–0.03 but was excluded from `main` to avoid potential proxy bias/leakage depending on operational recording rules.

### 💻 Confusion Matrix & Precision-Recall Curves (`main`, Test Split)

#### FNN
![FNN Confusion Matrix](reports/figures/cm_fnn_main_test.png)
![FNN PR Curve](reports/figures/pr_fnn_main_test.png)

#### TabNet
![TabNet Confusion Matrix](reports/figures/cm_tabnet_main_test.png)
![TabNet PR Curve](reports/figures/pr_tabnet_main_test.png)

#### XGBoost
![XGBoost Confusion Matrix](reports/figures/cm_xgb_main_test.png)
![XGBoost PR Curve](reports/figures/pr_xgb_main_test.png)

---

## 🔍 Detailed Error & Subgroup Analysis

Evaluated on **FNN (`main`, test split — 22,177 bookings)** from `reports/breakdown_fnn_main_test.csv`:

### By Hotel Type
| Hotel | Bookings | Cancel Rate | Precision | Recall | F1 | PR-AUC |
|-------|----------|-------------|-----------|--------|----|--------|
| **City Hotel** | 15,191 | 42.58% | 0.6418 | 0.7491 | 0.6913 | **0.7964** |
| **Resort Hotel** | 6,986 | 36.20% | 0.6480 | 0.6259 | 0.6368 | 0.7148 |

### By Lead Time Bucket (`lead_time`)
| Lead Time (days) | Bookings | Cancel Rate | Precision | Recall | F1 | PR-AUC |
|------------------|----------|-------------|-----------|--------|----|--------|
| `0–7` | 2,227 | 11.09% | 0.3023 | 0.1579 | 0.2074 | 0.2502 |
| `8–30` | 2,750 | 30.55% | 0.4935 | 0.2274 | 0.3113 | 0.4514 |
| `31–90` | 3,716 | 39.40% | 0.5738 | 0.5601 | 0.5669 | 0.6158 |
| `91–180` | 6,953 | 47.03% | 0.6477 | 0.8306 | 0.7279 | 0.8230 |
| `>180` | 6,531 | 48.64% | 0.6906 | 0.8382 | 0.7573 | **0.8481** |

### By Market Segment (`market_segment`)
| Segment | Bookings | Cancel Rate | Precision | Recall | F1 | PR-AUC |
|---------|----------|-------------|-----------|--------|----|--------|
| **Groups** | 2,317 | 67.67% | 0.8983 | 0.9126 | 0.9054 | **0.9826** |
| **Offline TA/TO** | 3,551 | 33.96% | 0.7544 | 0.6036 | 0.6707 | 0.7832 |
| **Corporate** | 593 | 25.80% | 0.8148 | 0.2876 | 0.4251 | 0.6905 |
| **Online TA** | 13,074 | 42.66% | 0.5786 | 0.7447 | 0.6513 | 0.6464 |
| **Aviation** | 71 | 22.54% | 1.0000 | 0.1250 | 0.2222 | 0.3570 |
| **Direct** | 2,469 | 18.71% | 0.3500 | 0.1515 | 0.2115 | 0.2984 |
| **Complementary** | 102 | 14.71% | 0.0000 | 0.0000 | 0.0000 | 0.2060 |

**Key Findings**:
- Predictive performance is strongest for **long lead-time bookings (`>90 days`)** and **Groups** (`PR-AUC = 0.9826`).
- Short lead-time (`0–7 days`) and **Direct / Complementary** bookings are much harder to predict because they carry fewer advance cancellation signals.

---

## 🧠 Explainable AI (SHAP)

### Top Global Feature Importance (`mean(|SHAP|)`, `main` Feature Set)

| Rank | Feature | FNN | TabNet | XGBoost |
|------|---------|-----|--------|---------|
| 1 | **Permintaan khusus** (`total_of_special_requests`) | **0.1170** | **0.1147** | **0.1277** |
| 2 | **Tipe pelanggan** (`customer_type`) | 0.0910 | 0.1000 | 0.1094 |
| 3 | **Segmen pasar** (`market_segment`) | 0.0802 | 0.0737 | 0.0421 |
| 4 | **Jarak pemesanan ke kedatangan** (`lead_time`) | 0.0732 | 0.0616 | 0.0699 |
| 5 | **Pembatalan sebelumnya** (`previous_cancellations`) | 0.0503 | 0.0570 | 0.0685 |
| 6 | **Agen** (`agent`) | 0.0757 | 0.0376 | 0.0441 |

### SHAP Summary & Bar Plots

#### FNN
![FNN SHAP Summary](reports/figures/shap_summary_fnn_main.png)
![FNN SHAP Bar](reports/figures/shap_bar_fnn_main.png)

#### TabNet
![TabNet SHAP Summary](reports/figures/shap_summary_tabnet_main.png)
![TabNet SHAP Bar](reports/figures/shap_bar_tabnet_main.png)

#### XGBoost
![XGBoost SHAP Summary](reports/figures/shap_summary_xgb_main.png)
![XGBoost SHAP Bar](reports/figures/shap_bar_xgb_main.png)

> **Limitations**: Data covers only two hotels in Portugal, reflects records up to one day before arrival (not booking time), tests only May–August 2017, and SHAP explains *model behavior* rather than causal reasons for cancellation.

---

## 📊 Comprehensive Model Comparison

| Model | ✅ Strengths | ⚠️ Weaknesses | 💡 Best Use Case |
|-------|-------------|---------------|------------------|
| **XGBoost** | Highest test PR-AUC (`0.7698`) & ROC-AUC (`0.8104`); lowest variance across seeds (`±0.0019`); fastest training & inference | Non-neural tree model; slightly higher test Brier than FNN (`0.1775`) | Tabular baseline & production ranking |
| **TabNet** | Highest test Recall (`0.7330`); built-in sequential attention masks; strong validation F1 (`0.6975`) | Highest Brier score (`0.1857`); slowest to train; larger threshold variance across seeds | High-recall alerting & interpretable neural selection |
| **FNN** | Best test Accuracy (`0.7315`), Precision (`0.6740`), and Brier (`0.1771`); best probability calibration; compact `[128, 64]` | Lower test Recall (`0.6616`); slightly lower PR-AUC (`0.7649`) | Default web app model for well-calibrated risk scores |

---

## 🎨 Key Features

### Mode Operator (Operational View)
- **Daftar Reservasi**: 3 KPI cards (total bookings, high risk, pending follow-up), search & risk/date filters, highest-risk-first sorting, detail panel with cancellation probability, 3 plain-language risk factors, action recommendations, and follow-up status saving.
- **Cek Reservasi Baru**: Clean input form with auto-calculated `lead_time`, validation, instant cancellation probability, and explanation.

### Mode Analis (Analytical View)
- **Perbandingan Model**: Interactive `val` / `test` metrics table with best-value highlighting and Chart.js visualizations.
- **Perbandingan Fitur**: Ablation study comparison across all 6 feature sets with dynamic metric switcher.
- **Arsitektur & Tuning**: 10-trial Random Search results parsed directly from training logs.
- **Uji Coba Prediksi**: Simultaneous side-by-side prediction using 1, 2, or 3 models with high/low-risk presets.
- **Dataset & Preprocessing**: Combined overview of raw vs cleaned dataset, before/after preprocessing table, and time-based split chart.
- **Hasil XAI SHAP**: Interactive Top-15 SHAP importance chart & table plus original **Summary / Bar** figures per model.
- **Panduan Kolom**: Human-readable dictionary of input columns and risk direction.
- **Pengaturan Model**: Switch active model and customize risk thresholds (`FNN` default: `36.1%` / `60.0%`).

### UX Enhancements
- **Dark Mode / Light Mode** toggle persisted in `localStorage` with high-contrast typography and adaptive Chart.js palettes.
- Clean **hidden scrollbars** across modern browsers while preserving smooth scrolling.

---

## 🚀 Installation

### Prerequisites
- Python 3.11+ and `pip`
- 4GB+ RAM recommended
- GPU optional (CPU works for inference and XGBoost/FNN training)

### Step 1: Clone Repository
```bash
git clone https://github.com/FarrelElian/hotel-cancelled-prediction.git
cd hotel-cancelled-prediction
```

### Step 2: Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Optional for testing/development:
pip install -r requirements-dev.txt
```

### Step 3: Add Raw Dataset (only if re-running preprocessing/training)
Download `hotel_bookings.csv` from Kaggle and place it in `data/raw/`.

---

## 💻 Usage

Run all commands from the project root directory.

### Run the Web Dashboard Locally
```bash
python -m app.app
```
Open `http://127.0.0.1:5000` (or the port configured by `$PORT`) in your browser.

### Full ML Pipeline (Optional Re-training)
```bash
python -m src.preprocessing
python -m src.train --model xgb
python -m src.train --model fnn
python -m src.train --model tabnet
python -m src.evaluate --split val     # tune model choice & thresholds
python -m src.evaluate --split test    # final unbiased evaluation
python -m src.explain                  # generate SHAP plots & CSVs
python -m pytest                       # run unit tests
```

### 📝 Process Logs
Every pipeline step generates a timestamped log inside `logs/` containing data shapes, feature lists, seeds, hyperparameters, per-epoch scores, and metrics. Aggregated evaluation results are stored in `reports/metrics.csv`.

---

## 🌐 Live Demo

Deployed via **Railway** (connected directly to GitHub for automatic redeployment on `git push`).

- **Repository**: [github.com/FarrelElian/hotel-cancelled-prediction](https://github.com/FarrelElian/hotel-cancelled-prediction)
- **Live URL**: *(Add your active Railway public domain URL here, e.g., `https://your-app.up.railway.app`)*

---

## 📁 Project Structure
```
hotel-cancelled-prediction/
├── app/                              # Flask web application
│   ├── __init__.py
│   ├── app.py                        # Routes & API endpoints (/api/predict, /api/explain, /api/metrics, /api/shap, ...)
│   ├── templates/
│   │   ├── base.html
│   │   ├── index.html                # Mode Operator
│   │   └── compare.html              # Mode Analis (8 tabs incl. Dataset & Preprocessing, Hasil XAI SHAP)
│   └── static/
│       ├── css/style.css             # Light & Dark theme styling, hidden scrollbars
│       └── js/main.js                # Interactive tables, Chart.js graphs, theme toggle
├── data/
│   ├── raw/                          # hotel_bookings.csv
│   └── processed/                    # train.csv, val.csv, test.csv, app_settings.json
├── logs/                             # Timestamped preprocessing, training, evaluation, XAI logs
├── models/                           # Trained model weights & preprocessors (FNN, TabNet, XGBoost)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_cek_preprocessing.ipynb
│   ├── 03_perbandingan_model.ipynb
│   └── 04_xai.ipynb
├── reports/
│   ├── metrics.csv                   # Aggregated experiment metrics
│   ├── breakdown_fnn_main_test.csv   # Subgroup error analysis
│   ├── shap_importance_*_main.csv    # Global SHAP tables
│   └── figures/                      # Confusion matrices, PR curves, SHAP summary & bar plots
├── src/
│   ├── config.py
│   ├── logger.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── model_fnn.py
│   ├── model_tabnet.py
│   ├── model_xgb.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── explain.py
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
└── README.md
```

---

## 🛠️ Technologies Used

### Deep Learning & Machine Learning
- ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) — Core programming language
- ![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white) — Feedforward Neural Network (FNN) & entity embeddings
- ![TabNet](https://img.shields.io/badge/pytorch--tabnet-Tabular%20DL-D32F2F) — Attentive interpretable deep tabular learning
- ![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-1E5B4F) — Gradient-boosted decision tree baseline
- ![scikit-learn](https://img.shields.io/badge/scikit--learn-Preprocessing%20%26%20Metrics-F7931E?logo=scikitlearn&logoColor=white) — `StandardScaler`, evaluation metrics, and PR curves

### Explainable AI (XAI)
- ![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-6A1B9A) — Global feature importance, summary plots, and local explanations

### Backend, Web & Deployment
- ![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000?logo=flask&logoColor=white) — Backend server and REST API (`/api/predict`, `/api/explain`, `/api/metrics`, `/api/shap`, `/api/tuning`, `/api/settings`)
- ![Gunicorn](https://img.shields.io/badge/Gunicorn-WSGI%20Server-499848?logo=gunicorn&logoColor=white) — Production WSGI server for Railway deployment
- ![HTML5](https://img.shields.io/badge/HTML5-Templates-E34F26?logo=html5&logoColor=white) — Jinja2 templates (`base.html`, `index.html`, `compare.html`)
- ![CSS3](https://img.shields.io/badge/CSS3-Styling-1572B6?logo=css3&logoColor=white) — Responsive Light/Dark Mode design and hidden scrollbars
- ![JavaScript](https://img.shields.io/badge/JavaScript-Frontend-F7DF1E?logo=javascript&logoColor=black) — Interactive filtering, tab switching, and API fetching
- ![Chart.js](https://img.shields.io/badge/Chart.js-Interactive%20Charts-FF6384?logo=chartdotjs&logoColor=white) — Dynamic dashboard charts with dark-mode theming
- ![Railway](https://img.shields.io/badge/Railway-Cloud%20Hosting-0B0D0E?logo=railway&logoColor=white) — Cloud deployment with GitHub auto-deploy

### Data Processing, Serialization & Visualization
- ![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white) — Cleaning, feature engineering, and time-based splitting
- ![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&logoColor=white) — Numerical arrays and vectorized matrix operations
- ![Matplotlib](https://img.shields.io/badge/Matplotlib-Static%20Plots-11557C) — Exporting Confusion Matrix, PR Curve, and SHAP figures
- ![Joblib](https://img.shields.io/badge/Joblib-Model%20Bundle-4A5D6C) — Saving/loading `Preprocessor` and metadata bundles (`.joblib`)

### Testing, Notebooks & Version Control
- ![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white) — EDA, preprocessing check, model comparison, and XAI exploration
- ![pytest](https://img.shields.io/badge/pytest-Unit%20Testing-0A9EDC?logo=pytest&logoColor=white) — Automated pipeline testing (`tests/test_pipeline.py`)
- ![Git](https://img.shields.io/badge/Git-Version%20Control-F05032?logo=git&logoColor=white) — Source tracking and branch workflow
- ![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?logo=github&logoColor=white) — Code hosting and CI/CD trigger for Railway

---

## 📈 Future Improvements
- Collect booking-time data snapshots rather than T-1 day records.
- Validate generalization across additional hotels outside Portugal.
- Perform rolling time-based cross-validation across all seasons.
- Apply post-hoc probability calibration (e.g., Platt / isotonic scaling).
- Connect live PMS/reservation database for real-time operator alerts.

---

## 📚 References
- Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22. [Link](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/)
- Arik, S. Ö., & Pfister, T. (2021). *TabNet: Attentive Interpretable Tabular Learning*. AAAI.
- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. NeurIPS.

---

## 👥 Contributors
- **Putera Farrel Elian** — Model development, preprocessing pipeline, Flask web dashboard, XAI analysis, deployment, and documentation.
- **Course Instructor / Lab Assistant**: *(Add name here)*

---

## 📝 License
This project code is licensed under the MIT License. Please review the dataset license on its [Kaggle page](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) before redistributing the raw dataset.

---

## 📞 Contact
- **Repository**: [GitHub](https://github.com/FarrelElian/hotel-cancelled-prediction)
- **GitHub**: [@FarrelElian](https://github.com/FarrelElian)
- **Email**: *(Add your email here)*

---

### ⭐ Star this repository if you found it helpful!

**Made for Machine Learning Course — University of Muhammadiyah Malang**

---

## 📊 Quick Stats

| Metric | Value |
|--------|-------|
| 🎯 Best Test PR-AUC | **0.7698** (XGBoost) |
| ⚖️ Best Test Calibration (Brier) | **0.1771** (FNN) |
| 📦 Models Trained | 3 + Dummy Baseline (3 seeds each) |
| 🗂️ Cleaned Dataset | 119,208 bookings (24 `main` features) |
| 🔍 Feature Ablation Sets | 6 configurations |
| 🏆 #1 SHAP Feature | `total_of_special_requests` |

---

**Last Updated**: December 2026 | **Version**: 1.0.0
