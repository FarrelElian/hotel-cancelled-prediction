# 🏨 Hotel Booking Cancellation Prediction
### Deep Learning-Based Tabular Classification with Explainable AI

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)

---

## 🎯 Overview

This project predicts whether a **hotel reservation will be canceled**, using data recorded no later than one day before arrival. It compares two deep learning models (**Feedforward Neural Network** and **TabNet**) against an **XGBoost** baseline, and serves predictions through a Flask web app with explanations.

### 🎓 Academic Context
- **Course**: Machine Learning D
- **Institution**: University of Muhammadiyah Malang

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

