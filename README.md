# FinTech Investor Prediction
---
> Capstone project predicting **which website visitors will invest** in a Saudi FinTech
> startup from raw clickstream logs — 95k activity events distilled into 2,950 user sessions,
> six ML models compared, and **XGBoost reaching 93% test accuracy**, plus Power BI
> dashboards for visitors and investors.
> Completed as the capstone of the **Big Data & AI Bootcamp** Machine Learning track,
> and since modernized into an **installable, tested Python package** with a
> **FastAPI scoring endpoint**, Docker image and CI.



## Overview

---
> A FinTech startup wants to know which visitors will invest, which will leave, and which
will start investing but drop out at the last step — without knowing visitor counts or
demographics in advance, since all that exists is the raw activity log. Working from one
week of anonymized website events (PostHog-style autocapture, provided as two datasets with
different schemas), this project engineers session-level behavioral features — duration,
pages visited, device, OS, browser, navigation paths, submit events — and trains classifiers
to segment visitors into investors, non-investors, and potential (drop-out) investors that
marketing can then target.



![Visitors Dashboard](screenshots/dashboard_visitors.png)


---

> The work is organized as three connected stages:

| Stage | Business Question |
|-------|------------------|
| Preprocessing | How do 95,818 raw clickstream events become 2,950 clean, feature-rich user sessions? |
| Behavioral EDA | How do investors behave differently — time on site, pages, devices, days of the week? |
| ML Modeling | Can we predict investment outcome (invest / not invest / drop out) before it happens? |

> Questions we set out to answer along the way:

- What kind of data does the website actually collect from its users?
- Which path do users usually take through the site, and how much time do they spend on it?
- Does average time per page differ between user types?
- Is the path where users spend the most time the one that leads to a completed investment?



## Technologies Used
---

- Python 3
- Pandas & NumPy
- Scikit-learn (SVM, KNN, Random Forest, Decision Tree, Gradient Boosting)
- XGBoost
- SMOTE (imbalanced-learn)
- Plotly
- Power BI
- Jupyter Notebook (Google Colab)


## Key Findings
---

- 79% of visitors did not invest, 17% invested, and 4% dropped out mid-investment — a class imbalance handled with SMOTE oversampling.
- Investors behave measurably differently: ~19 min average sessions vs ~9 min for non-investors, and ~80 pages visited vs ~21.
- iOS/Mobile Safari users invest at the highest rate, while Windows desktop users dominate non-investors; Tuesday is the busiest day.
- **XGBoost won model comparison with 93% test accuracy** (weighted precision 94%) over SVM (90%), Gradient Boosting (92%), Random Forest (93%), KNN (86%), and Decision Tree (85%).
- Because the classes are imbalanced and the business goal is catching *potential* investors, models were judged on recall for that class — not accuracy alone — which is where XGBoost beat the baseline most clearly.

> **Resources:** a detailed walkthrough of the preprocessing and EDA is in the team's
> [Medium blog post](https://medium.com/@RghdE/investments-analysis-dataset-predicting-customer-investment-based-on-visitors-activity-logs-using-b725ad1fa559).
> Datasets are anonymized (company masked, user IDs hashed). The preprocessed and final
> extracted datasets are committed (gzip); the raw export is excluded for size.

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
---
### XGBoost Confusion Matrix

![XGBoost Confusion Matrix](screenshots/xgboost_confusion_matrix.png)

## From Notebook to Service
---

The original notebook pipeline is now a package under [`src/investor_prediction/`](src/investor_prediction)
with the preprocessing, SMOTE oversampling and XGBoost model wrapped in a single
scikit-learn pipeline — so raw session rows go in and predictions come out, with
oversampling applied only at fit time to avoid leaking into evaluation.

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

Interactive API docs are at `localhost:8000/docs` once running.

**Test / Docker**

```bash
pytest                                      # unit + end-to-end API tests
docker build -t investor-prediction . && docker run -p 8000:8000 investor-prediction
```

Tests run on every push via [GitHub Actions](.github/workflows/ci.yml).

## Team Members
---
- Eman Alamari
- Maha Alhazzani
- Reema Alaswad
- Raghad Aleisa
- Aljohara Alkanhal
