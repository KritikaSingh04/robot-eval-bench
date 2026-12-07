<div align="center">

# 🛍️ D2C E-commerce Analytics Platform

**From raw order files to a daily pipeline, a growth dashboard, and an AI assistant that answers business questions in plain English.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![BigQuery](https://img.shields.io/badge/Google_BigQuery-warehouse-669DF6?logo=googlebigquery&logoColor=white)
![Airflow](https://img.shields.io/badge/Apache_Airflow-3.4-017CEE?logo=apacheairflow&logoColor=white)
![Metabase](https://img.shields.io/badge/Metabase-dashboard-509EE3?logo=metabase&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini_API-NL→SQL-8E75B2?logo=googlegemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-chat_app-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

[Overview](#-overview) · [Architecture](#%EF%B8%8F-architecture) · [Findings](#-key-findings) · [Ask the Data](#-ask-the-data-ai-assistant) · [Quick start](#-quick-start) · [Project structure](#-project-structure)

<img src="images/dashboard.png" alt="D2C Growth Dashboard in Metabase" width="900">

</div>

---

## 📌 Overview

Built on **~100k real orders** from the public [Olist e-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), this project covers the full analytics workflow a D2C data team runs:

| | Area | What it does | Tools |
|---|---|---|---|
| 🔄 | **Data pipeline** | Loads 9 raw CSV tables into BigQuery, builds 11 SQL models in three layers, runs 6 data-quality checks | Python, pandas, SQL, BigQuery |
| ⏱️ | **Orchestration** | Runs the whole pipeline daily as a 5-task DAG; a failed check stops the run before the dashboard reads bad data | Apache Airflow, Docker |
| 📊 | **BI dashboard** | GMV, repeat rate, month-on-month trend, cohort retention heatmap, category revenue, delivery performance | Metabase |
| 🤖 | **AI data product** | Chat app: ask a question, Gemini writes safe read-only SQL, the app runs it and explains the answer | Gemini API, Streamlit |

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["📁 Olist CSVs<br/>9 tables"] -->|load_raw.py| B[("BigQuery<br/>olist_raw")]
    B -->|staging| C["stg_* tables"]
    C -->|core| D["fct_orders<br/>fct_order_items<br/>dim_customers"]
    D -->|marts| E["mart_* tables"]
    E --> F{"6 quality<br/>checks"}
    F -->|pass| G["📊 Metabase<br/>dashboard"]
    D --> H["🤖 Ask the Data<br/>Gemini + Streamlit"]
    E --> H
    I["⏱️ Airflow<br/>daily DAG"] -. orchestrates .-> B
```

The Airflow DAG runs `load_raw → build_staging → build_core → build_marts → quality_checks`, each step only after the previous one succeeds.

<details>
<summary><b>📸 See a successful Airflow run</b></summary>
<br>
<img src="images/airflow_dag.png" alt="Airflow DAG with all five tasks successful" width="900">
</details>

<details>
<summary><b>🧱 Data model: what each layer contains</b></summary>
<br>

| Layer | Tables | Purpose |
|---|---|---|
| **Raw** (`olist_raw`) | 9 tables, every column as text | Data exactly as it arrived, plus a `_loaded_at` timestamp |
| **Staging** | `stg_orders`, `stg_order_items`, `stg_customers`, `stg_products`, `stg_payments` | Real types (timestamps, numbers), Portuguese categories translated to English |
| **Core** | `fct_orders`, `fct_order_items`, `dim_customers` | One row per order / order line / real customer, with a valid-order flag, delivery metrics and each customer's order number |
| **Marts** | `mart_monthly_kpis`, `mart_cohort_retention`, `mart_category_performance` | Small, ready-made tables for the dashboard |

Key modelling decisions:
- **Customers are counted by `customer_unique_id`.** Olist issues a new `customer_id` for every order, so counting that would make every buyer look new.
- **"Valid" orders exclude cancelled and unavailable ones**, so they never count as revenue or as a customer's first purchase.
- **Monthly marts cover Jan 2017 – Aug 2018**, because the months before and after have too few orders to be meaningful.
</details>

<details>
<summary><b>✅ Data-quality checks: the pipeline fails if any check finds a bad row</b></summary>
<br>

| Check | Why it matters |
|---|---|
| `fct_orders` has at least one row | Catches a load that silently produced nothing |
| `order_id` is unique in `fct_orders` | A duplicated order would double-count revenue |
| Every order has a purchase time | Orders without dates fall out of every monthly metric |
| Every order matched a customer | Unmatched orders disappear from customer metrics |
| No negative prices or freight | Bad values would distort GMV and AOV |
| `customer_unique_id` is unique in `dim_customers` | Duplicates would inflate customer counts and break retention |
</details>

---

## 💡 Key findings

*Olist data, Jan 2017 – Aug 2018. Money in Brazilian reais (R$).*

| Metric | Value |
|---|---|
| Total GMV | **R$15.7M** |
| Customers | **94,990** |
| Customers who ever ordered again | **3.04%** |
| Orders delivered on time | **90.3%** (8.0% late, 1.7% not delivered) |

- **📉 Growth came from acquisition, not retention.** New-customer cohorts grew more than **5x** during 2017 (752 → 4,130 first-time buyers per month), but month-1 retention stayed **below 1%** in every cohort.
- **💄 Health & beauty is the biggest and fastest-growing category.** It ranked **#1 by revenue (R$1.26M)**, and its monthly revenue grew roughly **ten-fold** (about R$13k → R$120k per month) while total GMV **plateaued at about R$1.0–1.15M per month through 2018**.
- **🔁 Even beauty buyers rarely return.** Their repeat rate (**2.8%**) is close to the overall average. Home categories retain best among the top categories: furniture_decor **4.6%**, bed_bath_table **4.5%**.
- **🛒 The biggest month was Nov 2017**, most likely Black Friday.

> [!NOTE]
> Olist is a Brazilian multi-seller marketplace, not a single-brand D2C company, so these numbers describe Olist. What transfers is the method: the same pipeline, metric definitions and cohort analysis apply directly to a D2C brand's own order data.

---

## 🤖 Ask the Data (AI assistant)

<img src="images/ask_the_data.png" alt="Ask the Data chat answering a question about monthly GMV" width="800">

Type a business question and get a plain-English answer, a chart, the table, and the SQL used. Follow-up questions keep the context, for example *"How did monthly GMV change during 2018?"* followed by *"what about 2017?"*

**Try asking**
- Which 5 categories brought in the most revenue?
- What share of customers ever placed a second order?
- Which states have the highest late delivery rate?
- What is the average order value for health_beauty vs all orders?

<details>
<summary><b>⚙️ How a question becomes a safe query</b></summary>
<br>

1. **Grounded prompt:** Gemini receives the live table schema (read from BigQuery `INFORMATION_SCHEMA`), table descriptions, business rules (valid orders only, money in R$, count customers by `customer_unique_id`) and worked examples.
2. **Safety checks:** the SQL must be one read-only `SELECT` / `WITH` statement on approved tables. Raw and staging tables, other datasets and other projects are blocked, as are keywords such as `DELETE`, `DROP` and `INSERT`.
3. **BigQuery dry run:** validates the query and confirms its statement type is `SELECT` before anything runs.
4. **Self-correction:** if a check or the dry run fails, the error goes back to the model for one corrected attempt.
5. **Limits:** at most 1 GB billed per query, and at most 1,000 rows returned.
6. **Plain-English answer:** a second short call summarises only the returned rows, so every statement can be checked against the table.
7. **Free-tier friendly:** on a rate-limit error (HTTP 429), the app waits and retries automatically.
</details>

<details>
<summary><b>📏 Accuracy evaluation: 20 business questions</b></summary>
<br>

`eval.py` asks each model 20 questions that each have a hand-written correct ("gold") query, runs both queries, and compares the results: same number of rows, every gold column matched, numbers within 1%.

| Model | Correct | Accuracy | Notes |
|---|---|---|---|
| `gemini-3.1-flash-lite` (default) | **20 / 20** | **100%** | No self-corrections needed |
| `gemini-3.5-flash` | 8 / 8 answered | 100% of answered | The run reached the free tier's request quota; quota errors are marked SKIP, not counted as wrong |

The benchmark is small and its questions are fairly direct, so this shows the grounding (schema, rules, examples) works rather than proving production-level accuracy. Harder multi-step and ambiguous questions are the next thing to add.
</details>

---

## 🚀 Quick start

<details open>
<summary><b>Prerequisites</b></summary>
<br>

- Python 3.10+ and [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- A Google Cloud project with BigQuery (the free sandbox works) and a **service-account key** with the *BigQuery Admin* role
- A free **Gemini API key** from [Google AI Studio](https://aistudio.google.com/)
- The [Olist CSVs from Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
</details>

**1. Set up**
```bash
git clone https://github.com/KritikaSingh04/d2c-ecommerce-analytics.git
cd d2c-ecommerce-analytics
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then fill in the values below
mkdir -p data/raw keys            # put the 9 Olist CSVs in data/raw/, your key at keys/bq-key.json
```

**2. Build the warehouse**
```bash
python load_raw.py --project YOUR_PROJECT_ID          # CSVs -> olist_raw
python run_transforms.py --project YOUR_PROJECT_ID    # all layers + quality checks
```

**3. Ask the Data**
```bash
streamlit run app.py              # opens http://localhost:8501
```

<details>
<summary><b>🔧 Configuration (<code>.env</code>)</b></summary>
<br>

| Variable | Example | Used for |
|---|---|---|
| `GEMINI_API_KEY` | `AIza...` | Gemini API calls |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Default model in the app and evaluation |
| `GCP_PROJECT` | `my-project-123` | BigQuery project ID |
| `GOOGLE_APPLICATION_CREDENTIALS` | `keys/bq-key.json` | BigQuery service-account key |

`.env`, `keys/` and `data/` are git-ignored, so keys and data never reach GitHub.
</details>

<details>
<summary><b>💻 More commands</b></summary>
<br>

```bash
# Rebuild one layer at a time (this is what each Airflow task runs)
python run_transforms.py --project YOUR_PROJECT_ID --layer staging   # or core, marts, checks

# See which Gemini models your key can use
python nl2sql.py --list-models

# Accuracy benchmark (use --pause to stay inside free-tier limits)
python eval.py --models gemini-3.1-flash-lite gemini-3.5-flash --pause 4
```
</details>

<details>
<summary><b>⏱️ Run the pipeline daily with Airflow</b></summary>
<br>

```bash
docker run -d --name airflow -p 8080:8080 \
  -v "$PWD/dags:/opt/airflow/dags" -v "$PWD:/opt/airflow/project" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/opt/airflow/project/keys/bq-key.json \
  -e GCP_PROJECT=YOUR_PROJECT_ID -e AIRFLOW__CORE__LOAD_EXAMPLES=False \
  -e _PIP_ADDITIONAL_REQUIREMENTS="google-cloud-bigquery pandas pyarrow" \
  apache/airflow:3.4.0 standalone

docker logs airflow 2>&1 | grep -i password   # admin password for http://localhost:8080
```
</details>

<details>
<summary><b>📊 Run the Metabase dashboard</b></summary>
<br>

```bash
docker run -d --name metabase -p 3000:3000 -v metabase-data:/metabase-data \
  -e MB_DB_FILE=/metabase-data/metabase.db metabase/metabase
```
Open http://localhost:3000, add BigQuery as a database with the same service-account key, and limit it to the `olist_analytics` dataset.
</details>

---

## 📁 Project structure

```
├── load_raw.py             # Extract + load: CSVs -> BigQuery olist_raw (all columns as text)
├── run_transforms.py       # Builds the SQL layers and runs quality checks (--layer option)
├── sql/                    # 11 SQL models, run in order: 01-05 staging, 06-08 core, 09-11 marts
├── dags/olist_pipeline.py  # Airflow DAG: 5 tasks, daily, one run at a time, retries
├── nl2sql.py               # Ask the Data engine: prompt, safety checks, dry run, self-correction
├── app.py                  # Streamlit chat interface
├── eval.py                 # 20-question execution-accuracy benchmark
├── .streamlit/config.toml  # App colour theme
├── images/                 # Screenshots used in this README
├── requirements.txt
└── .env.example            # Configuration template (the real .env is git-ignored)
```

---

## 🧭 What I'd do next in production

- [ ] **Incremental loads** instead of full reloads (loading takes about 70% of each pipeline run)
- [ ] Move the SQL models to **dbt** for lineage, documentation and built-in tests
- [ ] Run Airflow on a managed service such as **Cloud Composer**, with failure alerts
- [ ] Give the assistant its own **read-only service account**, on top of the query checks
- [ ] Use a paid tier or Vertex AI for private company data, so prompts aren't used for model training
- [ ] Add dashboard filters (date range, category, state) and a harder evaluation set

---

<div align="center">

**Kritika Singh** · [GitHub](https://github.com/KritikaSingh04) · kritika.singh2432@gmail.com

<sub>Data: <a href="https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce">Brazilian E-Commerce Public Dataset by Olist</a> (CC BY-NC-SA 4.0). Code: MIT License.</sub>

</div>
