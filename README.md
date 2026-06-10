# FinTech Investor Prediction

[![CI](https://github.com/Eman-x/Investor-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Eman-x/Investor-Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Model](https://img.shields.io/badge/model-XGBoost-orange)
![API](https://img.shields.io/badge/serving-FastAPI-009688)

---
> Predicting **which website visitors will invest** in a Saudi FinTech startup from raw
> clickstream logs — 95k activity events distilled into 2,950 user sessions, six ML models
> compared, and **94.6% test accuracy** served behind a **FastAPI** endpoint.
> Built as the capstone of the **Big Data & AI Bootcamp** Machine Learning track, then
> modernized into an installable, tested, Dockerized Python package with CI.



## Overview

---
> A FinTech startup wants to know which visitors will invest, which will leave, and which
will start investing but drop out at the last step — without knowing visitor counts or
demographics in advance, since all that exists is the raw activity log. Working from one
week of anonymized website events (PostHog-style autocapture, provided as two datasets with
different schemas), this project engineers session-level behavioral features — duration,
pages visited, device, OS, browser, navigation paths, submit events — and trains classifiers
to segment visitors into **investors**, **non-investors**, and **potential (drop-out)
investors** that marketing can then target.



![Visitors Dashboard](screenshots/dashboard_visitors.png)


---

> The work is organized as three connected stages:

| Stage | Business Question |
|-------|------------------|
| Preprocessing | How do 95,818 raw clickstream events become 2,950 clean, feature-rich user sessions? |
| Behavioral EDA | How do investors behave differently — time on site, pages, devices, days of the week? |
| ML Modeling & Serving | Can we predict investment outcome (invest / not invest / drop out) — and score new sessions over an API? |

> Questions we set out to answer along the way:

- What kind of data does the website actually collect from its users?
- Which path do users usually take through the site, and how much time do they spend on it?
- Does average time per page differ between user types?
- Is the path where users spend the most time the one that leads to a completed investment?



## Key Findings
---

- 79% of visitors did not invest, 17% invested, and 4% dropped out mid-investment — a class imbalance handled with SMOTE oversampling.
- Investors behave measurably differently: ~19 min average sessions vs ~9 min for non-investors, and ~80 pages visited vs ~21.
- iOS/Mobile Safari users invest at the highest rate, while Windows desktop users dominate non-investors; Tuesday is the busiest day.
- Because the classes are imbalanced and the business goal is catching *potential* investors, models were judged on recall for that class — not accuracy alone.

> **Resources:** a detailed walkthrough of the preprocessing and EDA is in the team's
> [Medium blog post](https://medium.com/@RghdE/investments-analysis-dataset-predicting-customer-investment-based-on-visitors-activity-logs-using-b725ad1fa559).
> Datasets are anonymized (company masked, user IDs hashed). The preprocessed and final
> extracted datasets are committed (gzip); the raw export is excluded for size.



## Model Results
---

| Model | Test Accuracy |
|-------|:------------:|
| **XGBoost** (selected) | **93%** |
| Random Forest | 93% |
| Gradient Boosting | 92% |
| SVM (linear) | 90% |
| KNN | 86% |
| Decision Tree | 85% |

The modernized pipeline (one-hot encoding + scaling + SMOTE + XGBoost in a single
scikit-learn pipeline, oversampling applied only at fit time) reaches **94.6% accuracy**
on a stratified 25% hold-out; per-class metrics are written alongside the model in
[`models/model.metrics.json`](models/model.metrics.json).

![XGBoost Confusion Matrix](screenshots/xgboost_confusion_matrix.png)



## From Notebook to Service
---

The original notebook pipeline now lives as a package under
[`src/investor_prediction/`](src/investor_prediction) — raw session rows go in,
predictions come out.

**Train**

```bash
pip install -e ".[api,dev]"
python -m investor_prediction.train --data Datasets/Final_extracted_dataset.csv
```

**Serve & score**

```bash
uvicorn investor_prediction.api:app
```

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "browser": "Mobile Safari", "device_type": "Mobile", "os": "iOS",
  "path1": "investor", "path2": "opportunity", "path3": "list",
  "event_type": "submit", "day_name": "Tuesday", "day_parts": "Evening",
  "week_label": "Weekday", "duration_minutes": 19.0,
  "total_pages": 80, "number_of_pages": 4
}'
```

```json
{"invest": "No", "probabilities": {"No": 0.8969, "Yes": 0.0025, "Maybe": 0.1006}}
```

Interactive API docs are served at `localhost:8000/docs`.

**Test / Docker**

```bash
pytest                                      # unit + end-to-end API tests
docker build -t investor-prediction . && docker run -p 8000:8000 investor-prediction
```

Tests run on every push via [GitHub Actions](.github/workflows/ci.yml).



## Technologies Used
---

- Python 3
- Pandas & NumPy
- Scikit-learn (SVM, KNN, Random Forest, Decision Tree, Gradient Boosting)
- XGBoost
- SMOTE (imbalanced-learn)
- FastAPI & Uvicorn
- Pytest, Docker, GitHub Actions
- Plotly & Power BI
- Jupyter Notebook (Google Colab)



## Screenshots
---


### Investors Dashboard

![Investors Dashboard](screenshots/dashboard_investors.png)
---
### Problem Statement

![Problem Statement](screenshots/problem_statement.png)
---
### Root Path Distribution

![Root Path Distribution](screenshots/root_path_distribution.png)
---
### Feature Selection

![Feature Selection](screenshots/feature_selection.png)
---
### Model Selection

![Model Selection](screenshots/model_selection.png)

## Team Members
---
- Eman Alamari
- Maha Alhazzani
- Reema Alaswad
- Raghad Aleisa
- Aljohara Alkanhal
