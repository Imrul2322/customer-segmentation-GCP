# Project IV — E-Commerce Customer Segmentation via Native ML (GCP)
## Full Technical Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Objectives](#2-business-objectives)
3. [Architecture Blueprint](#3-architecture-blueprint)
4. [Technology Stack](#4-technology-stack)
5. [Data Source Reference](#5-data-source-reference)
6. [Prerequisites & Environment Setup](#6-prerequisites--environment-setup)
7. [Repository Structure](#7-repository-structure)
8. [Configuration Reference](#8-configuration-reference)
9. [Layer-by-Layer Pipeline Walkthrough](#9-layer-by-layer-pipeline-walkthrough)
   - [9.1 Source Declarations](#91-source-declarations)
   - [9.2 Staging Layer](#92-staging-layer)
   - [9.3 Intermediate Layer](#93-intermediate-layer)
   - [9.4 Mart Layer — Feature Engineering](#94-mart-layer--feature-engineering)
   - [9.5 ML Layer — Model Training](#95-ml-layer--model-training)
   - [9.6 ML Layer — Predictions & Reporting](#96-ml-layer--predictions--reporting)
10. [Feature Engineering Deep Dive](#10-feature-engineering-deep-dive)
11. [Machine Learning: K-Means Theory & Implementation](#11-machine-learning-k-means-theory--implementation)
12. [Haversine Distance — Spatial Feature](#12-haversine-distance--spatial-feature)
13. [Model Evaluation & Hyperparameter Tuning](#13-model-evaluation--hyperparameter-tuning)
14. [Customer Personas — Interpretation Guide](#14-customer-personas--interpretation-guide)
15. [Supply Chain Diagnostic](#15-supply-chain-diagnostic)
16. [Dataform Workflow Orchestration](#16-dataform-workflow-orchestration)
17. [Data Quality Assertions](#17-data-quality-assertions)
18. [Deployment Guide](#18-deployment-guide)
19. [Running the Pipeline](#19-running-the-pipeline)
20. [Scheduling & Automation](#20-scheduling--automation)
21. [BI Integration](#21-bi-integration)
22. [Performance & Cost Considerations](#22-performance--cost-considerations)
23. [Troubleshooting](#23-troubleshooting)
24. [Glossary](#24-glossary)

---

## 1. Project Overview

This project implements a **fully warehouse-native** ELT (Extract, Load, Transform) analytics pipeline that applies unsupervised machine learning to segment e-commerce customers into distinct behavioral personas — all without moving data outside of Google BigQuery.

The pipeline reads from Google's publicly available **TheLook eCommerce** synthetic dataset, transforms raw transactional and behavioral data through a multi-layer dimensional model orchestrated by **Dataform**, and trains a **BigQuery ML K-Means clustering model** to automatically discover customer segments. The resulting segments are enriched with human-readable persona labels and activated for use by marketing, supply chain, and business intelligence teams.

### Core Design Principle: ELT Over ETL

Traditional ETL pipelines extract data from the warehouse, process it in an external system (Python, Spark, Databricks), and write results back. This project follows the modern **ELT paradigm**:

```
Traditional ETL (External Compute):
  BigQuery → Extract → Python/Spark → Transform/Train → Load back → BigQuery
  ❌ Data movement costs
  ❌ External infrastructure to maintain
  ❌ Security surface area (data leaves warehouse)
  ❌ Requires Python/ML engineering expertise

This Project — ELT (Native Compute):
  BigQuery → Transform in-place (SQLX) → Train in-place (BQML) → Results in BigQuery
  ✅ Zero data movement
  ✅ No external servers
  ✅ Analysts write SQL, not Python
  ✅ Scales automatically with BigQuery's distributed engine
```

---

## 2. Business Objectives

### Primary Objectives

| Objective | Method | Output |
|---|---|---|
| Identify distinct customer behavioral cohorts | K-Means clustering on RFM + behavioral features | `customer_segment_predictions` table |
| Generate actionable marketing personas | Cluster profiling + auto-labeling | `segment_persona_profiles` view |
| Diagnose high-return product/geography combinations | Cross-cluster return analysis | `return_logistics_analysis` view |
| Quantify supply chain bottlenecks | TIMESTAMP_DIFF on prep and transit times | Columns in `fct_customer_features` |
| Measure customer proximity to fulfillment network | Haversine distance calculation | `avg_distance_to_nearest_dc_miles` feature |

### Business Questions Answered

1. **Who are our most valuable customers and what do they have in common?**
2. **Which customer segment has the highest product return rate, and is it driven by geography, category, or brand?**
3. **Which customers are showing signs of churn (long recency, low engagement)?**
4. **Which acquisition channels produce the highest-LTV customer segments?**
5. **Are customers far from distribution centers experiencing worse delivery times, and does this correlate with return behavior?**
6. **What is the browse-to-buy conversion rate per segment, and who abandons carts most frequently?**

---

## 3. Architecture Blueprint

```
╔══════════════════════════════════════════════════════════════════════════════╗
║              bigquery-public-data.thelook_ecommerce (SOURCE)                ║
║    users │ orders │ order_items │ inventory_items │ distribution_centers     ║
║                              │ events                                        ║
╚══════════════════════════════╪═══════════════════════════════════════════════╝
                               │  (Declared via Dataform — never modified)
                               ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                      STAGING LAYER  (thelook_staging)                       ║
║                                                                              ║
║   stg_users                 stg_orders            stg_order_items            ║
║   stg_inventory_items       stg_distribution_centers    stg_events           ║
║                                                                              ║
║   Purpose: Type coercion · Null elimination · Flag derivation                ║
║   Materialization: VIEW (zero storage cost, always fresh)                    ║
╚══════════════════════════════╪═══════════════════════════════════════════════╝
                               │
                               ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                  INTERMEDIATE LAYER  (thelook_intermediate)                  ║
║                                                                              ║
║   int_customer_order_facts          int_customer_session_facts               ║
║   (Order × Inventory × DC join)     (Clickstream aggregated per user)        ║
║                                                                              ║
║   Purpose: Denormalization · Multi-table joins · Grain alignment             ║
║   Materialization: VIEW                                                      ║
╚══════════════════════════════╪═══════════════════════════════════════════════╝
                               │
                               ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                    MART LAYER  (thelook_dataform)                            ║
║                                                                              ║
║                      fct_customer_features                                   ║
║          16-dimensional feature vector · 1 row per customer                  ║
║   RFM + Returns + Logistics + Haversine + Behavioral + Demographic           ║
║                                                                              ║
║   Materialization: TABLE (partitioned by date, clustered by country/age)     ║
╚══════════════════════════════╪═══════════════════════════════════════════════╝
                               │
                               ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                      ML LAYER  (thelook_dataform)                            ║
║                                                                              ║
║   customer_segmentation_kmeans  ←─  CREATE OR REPLACE MODEL                 ║
║         (K-Means, k=5, STANDARDIZE_FEATURES=TRUE, KMEANS++)                 ║
║                    │                                                         ║
║                    ▼                                                         ║
║   customer_segment_predictions  ←─  ML.PREDICT → centroid_id per customer   ║
║                    │                                                         ║
║          ┌─────────┴──────────┐                                              ║
║          ▼                    ▼                                              ║
║  segment_persona_profiles  return_logistics_analysis                         ║
║  (Cluster summaries +      (Return rate by cluster                           ║
║   auto persona labels)      × DC × category × geo)                          ║
║                                                                              ║
║   model_evaluation  ←─  ML.EVALUATE → Davies-Bouldin Index                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
                               │
                               ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                    CONSUMPTION LAYER  (External)                             ║
║                                                                              ║
║   Looker Studio  │  Tableau  │  Power BI  │  Google Sheets  │  Vertex AI     ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

### Dataform Dependency Graph

```
thelook_sources
      │
      ├──► stg_users ──────────────────────────────────────────────┐
      ├──► stg_orders ──────────────────────────────┐              │
      ├──► stg_order_items ─────────────────┐        │              │
      ├──► stg_inventory_items ─────────────┤        │              │
      ├──► stg_distribution_centers ────────┤        │              │
      └──► stg_events                       │        │              │
                                            ▼        ▼              │
                              int_customer_order_facts               │
                                            │                        │
                              int_customer_session_facts ────────────┤
                                            │                        │
                                            └────────────────────────▼
                                                   fct_customer_features
                                                            │
                                              customer_segmentation_model
                                                            │
                                              customer_segment_predictions
                                                     │              │
                                       segment_persona_profiles   return_logistics_analysis
                                                     │
                                              model_evaluation
```

---

## 4. Technology Stack

| Component | Technology | Role |
|---|---|---|
| **Cloud Platform** | Google Cloud Platform (GCP) | Infrastructure host |
| **Data Warehouse** | Google BigQuery | Storage, compute, and ML execution |
| **Workflow Orchestration** | Google Dataform | CI/CD, dependency resolution, SQLX compilation |
| **Machine Learning** | BigQuery ML (BQML) | In-warehouse K-Means clustering |
| **Model Registry** | Vertex AI Model Registry | Model versioning and governance |
| **Query Language** | SQL + SQLX | Data transformation |
| **Scripting Language** | JavaScript (Node.js in Dataform) | Dynamic SQL generation, helper functions |
| **Source Dataset** | TheLook eCommerce (BigQuery Public Data) | Synthetic but realistic e-commerce data |
| **Version Control** | Git / GitHub / Cloud Source Repositories | Code versioning and Dataform workspace sync |

---

## 5. Data Source Reference

All source data resides in `bigquery-public-data.thelook_ecommerce`. This is a **read-only** Google-managed dataset — the project only reads from it via declared sources.

### Table Schemas

#### `users`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Unique user identifier |
| `first_name` | STRING | First name |
| `last_name` | STRING | Last name |
| `email` | STRING | Email address |
| `age` | INTEGER | Age in years |
| `gender` | STRING | Self-reported gender |
| `state` | STRING | US state or province |
| `city` | STRING | City |
| `country` | STRING | Country name |
| `latitude` | FLOAT | Shipping address latitude |
| `longitude` | FLOAT | Shipping address longitude |
| `traffic_source` | STRING | Acquisition channel |
| `created_at` | TIMESTAMP | Account creation time |

#### `orders`
| Column | Type | Description |
|---|---|---|
| `order_id` | INTEGER | Unique order identifier |
| `user_id` | INTEGER | FK to users.id |
| `status` | STRING | Order status (Complete, Returned, Processing, etc.) |
| `created_at` | TIMESTAMP | Order placement time |
| `shipped_at` | TIMESTAMP | Dispatch from warehouse |
| `delivered_at` | TIMESTAMP | Arrival at destination |
| `returned_at` | TIMESTAMP | Return initiation (NULL if kept) |
| `num_of_item` | INTEGER | Line item count |

#### `order_items`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Unique line item identifier |
| `order_id` | INTEGER | FK to orders.order_id |
| `user_id` | INTEGER | FK to users.id |
| `product_id` | INTEGER | FK to products.id |
| `inventory_item_id` | INTEGER | FK to inventory_items.id |
| `status` | STRING | Item-level status |
| `sale_price` | FLOAT | Final price paid |
| `created_at` | TIMESTAMP | Item creation time |
| `returned_at` | TIMESTAMP | Return time (NULL if kept) |

#### `inventory_items`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Unique inventory unit ID |
| `product_id` | INTEGER | FK to products.id |
| `product_distribution_center_id` | INTEGER | FK to distribution_centers.id |
| `product_category` | STRING | Category (Tops, Pants, etc.) |
| `product_brand` | STRING | Brand name |
| `product_department` | STRING | Men / Women / Kids |
| `cost` | FLOAT | Unit procurement cost |
| `product_retail_price` | FLOAT | MSRP |
| `created_at` | TIMESTAMP | Entered inventory |
| `sold_at` | TIMESTAMP | Sold (NULL if in stock) |

#### `distribution_centers`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Unique DC identifier |
| `name` | STRING | DC name (e.g., Memphis TN) |
| `latitude` | FLOAT | DC latitude |
| `longitude` | FLOAT | DC longitude |

#### `events`
| Column | Type | Description |
|---|---|---|
| `id` | INTEGER | Unique event ID |
| `user_id` | INTEGER | FK to users.id (NULL = anonymous) |
| `session_id` | STRING | Browser session grouping key |
| `event_type` | STRING | page / product / cart / purchase / cancel |
| `traffic_source` | STRING | Acquisition channel |
| `browser` | STRING | Browser agent |
| `created_at` | TIMESTAMP | Event timestamp |

---

## 6. Prerequisites & Environment Setup

### Required GCP Services

Enable the following APIs in your GCP project:

```bash
gcloud services enable bigquery.googleapis.com
gcloud services enable dataform.googleapis.com
gcloud services enable bigquerystorage.googleapis.com
gcloud services enable aiplatform.googleapis.com     # Required for Vertex AI Model Registry
```

### IAM Roles Required

Assign the following roles to your Dataform service account:

| Role | Purpose |
|---|---|
| `roles/bigquery.dataEditor` | Read/write BigQuery tables and views |
| `roles/bigquery.jobUser` | Run BigQuery jobs (queries, model training) |
| `roles/dataform.editor` | Manage Dataform workspaces and executions |
| `roles/aiplatform.user` | Register models to Vertex AI registry |
| `roles/bigquery.dataViewer` on `bigquery-public-data` | Read TheLook source tables |

### IAM Setup via CLI

```bash
export PROJECT_ID="your-gcp-project-id"
export SA_EMAIL="dataform-sa@${PROJECT_ID}.iam.gserviceaccount.com"

# Create service account
gcloud iam service-accounts create dataform-sa \
  --display-name="Dataform Service Account" \
  --project=${PROJECT_ID}

# Assign roles
for ROLE in \
  roles/bigquery.dataEditor \
  roles/bigquery.jobUser \
  roles/dataform.editor \
  roles/aiplatform.user; do
  gcloud projects add-iam-policy-binding ${PROJECT_ID} \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}"
done
```

### BigQuery Datasets to Pre-Create

Dataform will create tables/views inside these datasets. Create them before the first run:

```bash
for DATASET in thelook_staging thelook_intermediate thelook_dataform thelook_dataform_assertions; do
  bq mk \
    --dataset \
    --location=US \
    --project_id=${PROJECT_ID} \
    ${PROJECT_ID}:${DATASET}
done
```

### Dataform CLI Installation (Local Development)

```bash
# Install Node.js 18+ first, then:
npm install -g @dataform/cli

# Authenticate
gcloud auth application-default login

# Verify installation
dataform --version
```

---

## 7. Repository Structure

```
customer-segmentation-gcp/
│
├── workflow_settings.yaml              ← Dataform project config, execution vars
├── dataform.json                       ← BigQuery warehouse config (legacy compat)
├── .gitignore                          ← Excludes credentials, node_modules
│
├── includes/
│   └── haversine.js                    ← Reusable Haversine distance JS functions
│
└── definitions/
    ├── sources/
    │   └── thelook_sources.sqlx        ← 7 external source table declarations
    │
    ├── staging/                        ← Layer 1: Type-safe, clean views
    │   ├── stg_users.sqlx
    │   ├── stg_orders.sqlx
    │   ├── stg_order_items.sqlx
    │   ├── stg_inventory_items.sqlx
    │   ├── stg_distribution_centers.sqlx
    │   └── stg_events.sqlx
    │
    ├── intermediate/                   ← Layer 2: Denormalized join models
    │   ├── int_customer_order_facts.sqlx
    │   └── int_customer_session_facts.sqlx
    │
    ├── marts/                          ← Layer 3: Customer-grain feature table
    │   └── fct_customer_features.sqlx
    │
    └── ml/                             ← Layer 4: BigQuery ML training + serving
        ├── customer_segmentation_model.sqlx    ← CREATE OR REPLACE MODEL
        ├── customer_segment_predictions.sqlx   ← ML.PREDICT
        ├── model_evaluation.sqlx               ← ML.EVALUATE (Davies-Bouldin)
        ├── segment_persona_profiles.sqlx       ← Cluster summaries + persona names
        └── return_logistics_analysis.sqlx      ← Return rate by cluster × DC × geo
```

---

## 8. Configuration Reference

### `workflow_settings.yaml`

```yaml
defaultProject: your-gcp-project-id   # GCP project ID — MUST update before deploying
defaultLocation: US                    # BigQuery region (US, EU, us-central1, etc.)
defaultDataset: thelook_dataform       # Default output dataset
defaultAssertionDataset: thelook_dataform_assertions  # Dataset for assertion failures

vars:
  execution_date: "CURRENT_DATE()"     # Used in time-bounded queries
  lookback_days: "365"                 # Historical window for feature computation
  clustering_k: "5"                    # Number of K-Means clusters (tune 3–7)
  min_orders_threshold: "2"           # Minimum orders to include a customer in ML
```

### Key Variable Descriptions

| Variable | Default | Description | Tuning Guidance |
|---|---|---|---|
| `clustering_k` | `5` | Number of customer segments to discover | Run 3–7, pick k with lowest Davies-Bouldin index |
| `min_orders_threshold` | `2` | Minimum lifetime orders for ML inclusion | Raise to `3` to focus on repeat buyers; lower to `1` to include one-time purchasers |
| `lookback_days` | `365` | Recency window for feature computation | Use `730` for a 2-year window on datasets with older history |

### Overriding Variables at Runtime

```bash
# Train with 6 clusters instead of 5
dataform run --vars=clustering_k=6

# Use a 2-year lookback window
dataform run --vars=lookback_days=730,clustering_k=5
```

---

## 9. Layer-by-Layer Pipeline Walkthrough

### 9.1 Source Declarations

**File:** `definitions/sources/thelook_sources.sqlx`

Source declarations tell Dataform that certain tables exist in an external project (`bigquery-public-data`) and should be treated as upstream dependencies in the lineage graph. Dataform generates correct `ref()` lookups and prevents accidental writes to source tables.

```sql
config {
  type: "declaration",
  database: "bigquery-public-data",
  schema: "thelook_ecommerce",
  name: "users"
}
```

No SQL query is written for declarations — they are purely metadata registrations.

**Why this matters:** Without declarations, downstream `ref()` calls would fail to resolve. With them, Dataform's UI renders the full dependency lineage from raw source to ML output.

---

### 9.2 Staging Layer

**Schema:** `thelook_staging`
**Materialization:** `VIEW` (no storage cost; always reflects latest source data)

Each staging file performs three categories of transformation:

#### Type Coercion
Source tables store coordinates as `STRING` in some regions. All staging views explicitly cast to `FLOAT64`:
```sql
CAST(latitude  AS FLOAT64) AS latitude,
CAST(longitude AS FLOAT64) AS longitude,
CAST(sale_price AS FLOAT64) AS sale_price,
CAST(cost       AS FLOAT64) AS cost
```

#### Null Elimination
Filter clauses remove records that would cause downstream `JOIN` failures or divide-by-zero in derived metrics:
```sql
WHERE
  id         IS NOT NULL
  AND latitude  IS NOT NULL
  AND longitude IS NOT NULL
  AND age    BETWEEN 18 AND 90
```

#### Derived Flags and Labels
Simple business logic computed once and reused across all downstream layers:
```sql
-- stg_orders: boolean return flag
returned_at IS NOT NULL AS is_returned,

-- stg_orders: timing metrics
TIMESTAMP_DIFF(shipped_at,   created_at, HOUR) AS prep_time_hours,
TIMESTAMP_DIFF(delivered_at, shipped_at, HOUR) AS transit_time_hours,

-- stg_users: ordinal age bucket
CASE
  WHEN age < 25              THEN '18-24'
  WHEN age BETWEEN 25 AND 34 THEN '25-34'
  ...
END AS age_bucket,

-- stg_inventory_items: gross margin
SAFE_DIVIDE(product_retail_price - cost, product_retail_price) * 100 AS gross_margin_pct
```

#### Staging File Summary

| File | Source Table | Key Transformations |
|---|---|---|
| `stg_users` | `users` | Float cast on lat/lon, age bucket derivation, null guard |
| `stg_orders` | `orders` | Status bucketing, prep/transit time TIMESTAMP_DIFF, return flag |
| `stg_order_items` | `order_items` | Float cast on sale_price, is_returned flag, sale_price > 0 guard |
| `stg_inventory_items` | `inventory_items` | Float cast on cost/retail_price, gross_margin_pct derivation |
| `stg_distribution_centers` | `distribution_centers` | Float cast on lat/lon, column rename (dc_id, dc_name) |
| `stg_events` | `events` | LOWER(event_type), is_purchase / is_cancel flags, null session guard |

---

### 9.3 Intermediate Layer

**Schema:** `thelook_intermediate`
**Materialization:** `VIEW`

Intermediate models join multiple staging tables to produce subject-specific denormalized views. They isolate complex multi-table join logic from both staging (too raw) and the mart (too aggregated).

#### `int_customer_order_facts`

Joins staging tables to create a **line-item grain** record enriched with all context needed for customer-level aggregation:

```
stg_order_items
    INNER JOIN stg_orders            (order header: status, timing)
    LEFT JOIN  stg_inventory_items   (product: category, brand, cost, DC FK)
    LEFT JOIN  stg_distribution_centers (DC: name, lat, lon)
```

Output: One row per `order_item_id`, containing the fulfilling DC's geographic coordinates alongside item financials and return status.

**Why LEFT JOIN for inventory/DC?** Some order items may reference inventory records that have been purged from the system. LEFT JOIN ensures no order items are silently dropped — the ML pipeline uses `COALESCE(..., 0.0)` to handle NULLs downstream.

#### `int_customer_session_facts`

Aggregates the clickstream `stg_events` table to **user grain**, computing behavioral metrics:

```sql
COUNT(DISTINCT session_id)           AS total_sessions,
COUNTIF(is_purchase)                 AS purchase_events,
COUNTIF(is_cancel)                   AS cancel_events,
SAFE_DIVIDE(purchase_events, total_sessions) AS session_conversion_rate,
SAFE_DIVIDE(cancel_events, total_events)     AS cancel_rate
```

The **dominant traffic source and browser** are extracted using BigQuery's `ARRAY_AGG ... ORDER BY count DESC LIMIT 1` pattern — BigQuery's idiomatic equivalent of a SQL `MODE()` function:

```sql
-- Find most frequent traffic source per user
ARRAY_AGG(traffic_source ORDER BY src_cnt DESC LIMIT 1)[OFFSET(0)]
  AS dominant_traffic_source
```

---

### 9.4 Mart Layer — Feature Engineering

**File:** `definitions/marts/fct_customer_features.sqlx`
**Schema:** `thelook_dataform`
**Materialization:** `TABLE`
**Partitioning:** `DATE(cohort_date)` — enables efficient time-range queries
**Clustering:** `country`, `age_bucket` — optimizes BI queries that filter by region or demographic

This is the **central artifact** of the entire pipeline. It produces a single, wide feature table at customer grain with 16 engineered dimensions suitable for direct use as `CREATE MODEL` training input.

The file uses five CTEs before the final SELECT:

| CTE | Purpose |
|---|---|
| `order_metrics` | Aggregates order-item facts to customer grain (RFM, return counts, margin, timing) |
| `dominant_category` | Extracts most-purchased product category per customer |
| `dominant_department` | Extracts most-purchased department per customer |
| `avg_dc_distance` | Computes mean Haversine distance across all fulfilled orders |
| *(Final SELECT)* | Joins all CTEs + staging users + session facts into the wide feature row |

**HAVING clause for minimum order threshold:**
```sql
HAVING COUNT(DISTINCT order_id) >= CAST(${dataform.projectConfig.vars.min_orders_threshold} AS INT64)
```
This ensures customers with only one order (potentially one-time buyers or test accounts) do not skew the clustering if the business prefers to segment only established customers. Controlled via `workflow_settings.yaml`.

---

### 9.5 ML Layer — Model Training

**File:** `definitions/ml/customer_segmentation_model.sqlx`
**Type:** `operations` (executes a DDL statement, does not define a table/view)

The `operations` type in Dataform is used for statements that have side effects — in this case, creating a BigQuery ML model object. Dataform will re-execute this on every pipeline run, effectively retraining the model on the latest feature snapshot.

```sql
CREATE OR REPLACE MODEL `project.thelook_dataform.customer_segmentation_kmeans`
OPTIONS (
  model_type           = 'kmeans',
  num_clusters         = 5,
  standardize_features = TRUE,
  kmeans_init_method   = 'KMEANS++',
  distance_type        = 'EUCLIDEAN',
  max_iterations       = 50,
  early_stop           = TRUE,
  min_relative_progress = 0.01,
  model_registry       = 'vertex_ai',
  vertex_ai_model_id   = 'customer-segmentation-kmeans'
)
AS SELECT [features] FROM fct_customer_features WHERE [outlier_filters];
```

**Outlier filters applied before training:**
```sql
WHERE
  recency_days              <= 730        -- exclude inactive 2+ years
  AND monetary_total_usd     BETWEEN 1 AND 100000   -- exclude extreme outliers
  AND return_rate            BETWEEN 0 AND 1         -- sanity check
  AND avg_prep_time_hours    BETWEEN 0 AND 720       -- max 30-day prep
  AND avg_transit_time_hours BETWEEN 0 AND 720       -- max 30-day transit
```

---

### 9.6 ML Layer — Predictions & Reporting

#### `customer_segment_predictions`
Applies `ML.PREDICT` to the full customer base (same outlier filters as training) and materializes as a TABLE with `centroid_id` appended to each customer row. Stored physically so BI tools can query without re-running inference on every dashboard load.

#### `segment_persona_profiles`
Aggregates prediction results to cluster grain and computes summary statistics per centroid, then applies a `CASE` expression to auto-assign business persona labels based on threshold rules. Uses `APPROX_TOP_COUNT` — a BigQuery approximate aggregation function — to find the dominant category/department/channel per cluster efficiently at scale.

#### `return_logistics_analysis`
Joins cluster predictions back to the order-item grain via `int_customer_order_facts` to decompose return rates across the combination of `centroid_id × dc_name × product_category × state`. Includes re-computed Haversine distance at query time for operations-team dashboards.

#### `model_evaluation`
Wraps `ML.EVALUATE()` in a view so it can be queried after any training run:
```sql
SELECT davies_bouldin_index, mean_squared_distance AS within_cluster_sum_squares
FROM ML.EVALUATE(MODEL `...customer_segmentation_kmeans`)
```

---

## 10. Feature Engineering Deep Dive

### Complete Feature Vector

| # | Feature Name | Category | Formula / Source | ML Signal |
|---|---|---|---|---|
| 1 | `recency_days` | RFM | `DATE_DIFF(CURRENT_DATE, MAX(order_date), DAY)` | Low value = active customer |
| 2 | `frequency` | RFM | `COUNT(DISTINCT order_id)` | High = loyal customer |
| 3 | `monetary_total_usd` | RFM | `SUM(sale_price)` | High = high-value customer |
| 4 | `avg_order_value_usd` | RFM | `monetary_total / frequency` | High AOV = premium buyer |
| 5 | `return_rate` | Returns | `items_returned / items_purchased` | High = fit/quality issues |
| 6 | `total_items_purchased` | Volume | `COUNT(order_item_id)` | Purchase depth |
| 7 | `avg_prep_time_hours` | Logistics | `AVG(TIMESTAMP_DIFF(shipped_at, created_at, HOUR))` | Fulfillment efficiency |
| 8 | `avg_transit_time_hours` | Logistics | `AVG(TIMESTAMP_DIFF(delivered_at, shipped_at, HOUR))` | Carrier performance |
| 9 | `avg_distance_to_nearest_dc_miles` | Spatial | Haversine(user_coords, dc_coords) | Shipping cost proxy |
| 10 | `unique_categories_purchased` | Product Mix | `COUNT(DISTINCT product_category)` | Breadth vs. niche buyer |
| 11 | `avg_item_gross_margin_pct` | Product Mix | `AVG((retail - cost) / retail * 100)` | Premium vs. discount buyer |
| 12 | `total_sessions` | Behavioral | `COUNT(DISTINCT session_id)` from events | Browse engagement depth |
| 13 | `session_conversion_rate` | Behavioral | `purchase_events / total_sessions` | Buy intent efficiency |
| 14 | `cancel_rate` | Behavioral | `cancel_events / total_events` | Cart abandonment signal |
| 15 | `age` | Demographic | Raw from `stg_users` | Generational cohort |
| 16 | `gender` | Demographic | One-hot encoded by BQML | Category-level preferences |

### Why These Features?

**RFM (Recency, Frequency, Monetary)** is the foundational framework in customer analytics. Customers who bought recently (low recency), buy often (high frequency), and spend a lot (high monetary) are classically the most valuable segment. K-Means on pure RFM is a well-established baseline.

**Return Rate** adds a critical dimension that pure RFM misses. A customer with high monetary value but 50% return rate has far lower net revenue contribution than their gross spend implies.

**Logistics Features** (prep time, transit time, DC distance) are included for supply chain insight. If a cluster with high return rates also shows consistently long transit times, operations can investigate whether delivery damage is a root cause.

**Behavioral Features** (session conversion rate, cancel rate) differentiate customers who browse extensively before buying from those who convert immediately — useful for retargeting strategy.

**Standardization** is essential because features have wildly different scales:
- `monetary_total_usd` ranges from ~$10 to ~$50,000
- `return_rate` ranges from 0.0 to 1.0
- Without standardization, monetary value would dominate the Euclidean distance calculation and override all other signals

---

## 11. Machine Learning: K-Means Theory & Implementation

### Algorithm Overview

K-Means is an **unsupervised** clustering algorithm — it discovers natural groupings in data without being told the correct answer. It belongs to the family of **centroid-based** clustering methods.

### Mathematical Objective

The algorithm minimizes the **within-cluster sum of squared distances** (WCSS):

$$\arg\min_{S} \sum_{i=1}^{k} \sum_{\mathbf{x} \in S_i} \left\| \mathbf{x} - \boldsymbol{\mu}_i \right\|^2$$

Where:
- $k$ = number of clusters (hyperparameter, default 5)
- $S_i$ = the set of all customers assigned to cluster $i$
- $\mathbf{x}$ = the 16-dimensional standardized feature vector of a customer
- $\boldsymbol{\mu}_i$ = the centroid (mean feature vector) of cluster $i$

### Algorithm Steps

```
1. INITIALIZATION (KMEANS++):
   - Place first centroid randomly
   - For each subsequent centroid: choose the point with probability
     proportional to its squared distance from the nearest existing centroid
   - Produces better initial placement vs. pure random, reducing iterations needed

2. ASSIGNMENT:
   - For every customer x, compute Euclidean distance to all k centroids
   - Assign x to the nearest centroid: S_i = { x : ||x - μ_i|| ≤ ||x - μ_j|| ∀j }

3. UPDATE:
   - Recompute each centroid as the mean of all assigned points:
     μ_i = (1/|S_i|) Σ x∈S_i x

4. CONVERGENCE CHECK:
   - If centroids moved less than min_relative_progress (0.01 = 1%) → stop
   - If max_iterations (50) reached → stop
   - Else → return to step 2
```

### BQML-Specific Implementation Notes

| Option | Value | Why |
|---|---|---|
| `standardize_features = TRUE` | Applied | Z-score normalization per feature; prevents scale dominance |
| `kmeans_init_method = 'KMEANS++'` | KMEANS++ | Smarter initialization; fewer iterations to convergence |
| `distance_type = 'EUCLIDEAN'` | Euclidean | Standard for continuous numeric features |
| `max_iterations = 50` | 50 | Upper bound; early_stop will typically terminate before this |
| `early_stop = TRUE` | Enabled | Stops when centroids stabilize; saves compute cost |
| `min_relative_progress = 0.01` | 1% | Convergence threshold |
| `model_registry = 'vertex_ai'` | Vertex AI | Registers trained model for governance and serving |

### What BQML Does Automatically

BigQuery ML handles the following transparently:
- **Distributed training** across BigQuery's Dremel compute engine
- **One-hot encoding** of categorical features (`gender`, `dominant_department`, `dominant_traffic_source`, `age_bucket`)
- **Z-score standardization** per feature when `standardize_features = TRUE`
- **Compute provisioning** — no cluster sizing required
- **Model serialization** — model artifacts stored as a first-class BigQuery object

---

## 12. Haversine Distance — Spatial Feature

### Why Measure DC Distance?

Customers located far from their fulfilling distribution center experience:
- Higher shipping costs (which may be partially subsidized by the retailer)
- Longer transit times (correlated with damage in transit and return initiation)
- Different service level agreement (SLA) compliance rates

This spatial feature adds a **logistics cost dimension** to customer segmentation that pure transaction-based features cannot capture.

### Formula

The Haversine formula computes the **great-circle distance** — the shortest path between two points on a sphere — using spherical trigonometry:

$$d = 2R \cdot \arcsin\!\left(\sqrt{\sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos(\phi_1)\cos(\phi_2)\sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right)}\right)$$

Where:
- $R$ = 3,958.8 miles (mean Earth radius)
- $\phi_1, \phi_2$ = latitudes of the two points in radians
- $\lambda_1, \lambda_2$ = longitudes in radians

### BigQuery SQL Implementation

```sql
(
  2 * 3958.8 * ASIN(
    SQRT(
      POW(SIN((RADIANS(dc_lat) - RADIANS(user_lat)) / 2.0), 2)
      + COS(RADIANS(user_lat))
        * COS(RADIANS(dc_lat))
        * POW(SIN((RADIANS(dc_lon) - RADIANS(user_lon)) / 2.0), 2)
    )
  )
)
```

### JavaScript Abstraction

The formula is encapsulated in `includes/haversine.js` and invoked in SQLX files via:

```javascript
const { haversineDistanceMiles } = require("includes/haversine");

// Inside a SQLX SELECT clause:
AVG(
  ${haversineDistanceMiles("u.latitude", "u.longitude", "cof.dc_latitude", "cof.dc_longitude")}
) AS avg_distance_to_nearest_dc_miles
```

Dataform's JavaScript engine resolves this at **compile time**, substituting the SQL expression before sending the query to BigQuery. The output is a plain SQL string — BigQuery never sees JavaScript.

### Distance Tier Buckets

A secondary helper function `distanceTier()` in `haversine.js` converts continuous miles into an interpretable categorical feature for reporting purposes:

| Tier | Distance | Interpretation |
|---|---|---|
| `local` | < 100 miles | Customer is very close to their DC; minimal shipping cost |
| `regional` | 100–499 miles | Standard regional fulfillment |
| `national` | 500–1,499 miles | Cross-region shipping; moderate cost and transit time |
| `cross_country` | ≥ 1,500 miles | End-to-end continental shipping; highest cost and delay risk |

---

## 13. Model Evaluation & Hyperparameter Tuning

### Davies-Bouldin Index

BigQuery ML automatically computes the **Davies-Bouldin Index (DBI)** — the standard metric for evaluating unsupervised clustering quality.

$$DBI = \frac{1}{k} \sum_{i=1}^{k} \max_{j \neq i} \left( \frac{\sigma_i + \sigma_j}{d(c_i, c_j)} \right)$$

Where:
- $\sigma_i$ = average distance from all points in cluster $i$ to centroid $c_i$ (within-cluster scatter)
- $d(c_i, c_j)$ = distance between centroids $i$ and $j$ (between-cluster separation)

**Lower DBI = better clustering** (tighter clusters that are further apart from each other).

### Elbow Method for Selecting k

Run the pipeline for k = 3, 4, 5, 6, 7 and record `within_cluster_sum_squares` from `model_evaluation`:

```bash
for k in 3 4 5 6 7; do
  dataform run \
    --actions=customer_segmentation_model,model_evaluation \
    --vars=clustering_k=${k}
done
```

Then query:
```sql
SELECT davies_bouldin_index, within_cluster_sum_squares, evaluated_at
FROM `project.thelook_dataform.model_evaluation`
ORDER BY evaluated_at;
```

Plot `within_cluster_sum_squares` vs. k. The **elbow** — the point where the curve's rate of decrease sharply flattens — indicates the optimal k. Validate the choice against `davies_bouldin_index` to confirm cluster separation.

### Typical Elbow Curve Pattern

```
WCSS
 │
 ●  ← k=3: large within-cluster variance
 │╲
 │ ╲
 │  ●  ← k=4: significant drop
 │   ╲
 │    ●  ← k=5: ELBOW — marginal gain diminishes here
 │     ╲──●──●──●  ← k=6,7: diminishing returns + overfitting risk
 └──────────────── k
```

---

## 14. Customer Personas — Interpretation Guide

After running `segment_persona_profiles`, each cluster is auto-labeled. The following are the expected archetypes based on typical TheLook data distributions:

### Persona 1: High-Value Loyalists
```
Signals:   LTV > $500 · return_rate < 10% · frequency > 5
Behavior:  Consistent repeat buyers · low browse-to-buy friction
Geography: Often near major DCs (short transit, low return triggers)
Action:    VIP rewards programs · early product access · loyalty tier upgrades
```

### Persona 2: Big Spenders / High Returners
```
Signals:   LTV > $500 · return_rate > 25% · avg_order_value high
Behavior:  Buy premium items in bulk, return what doesn't fit
Geography: May be far from DCs (sizing can't be pre-checked in store)
Action:    AR try-on investment · improved size guides · fit confirmation before ship
```

### Persona 3: Frequent Budget Shoppers
```
Signals:   frequency > 5 · monetary_total < $200 · low AOV
Behavior:  Buy often but in small, discounted transactions
Geography: Varied — not geography-driven
Action:    Bundle promotions · "complete the look" cross-sells · loyalty points
```

### Persona 4: Lapsed Customers
```
Signals:   recency_days > 180 · frequency < 3
Behavior:  Tried the platform, stopped engaging
Geography: Varied
Action:    Win-back email sequence · discount offer · "We miss you" campaign
```

### Persona 5: Window Shoppers
```
Signals:   high total_sessions · session_conversion_rate < 5% · cancel_rate > 20%
Behavior:  Browse extensively, rarely commit to purchase
Geography: Varied
Action:    Retargeting ads · exit-intent pop-ups · "saved items" reminder emails
```

### Persona Label Update Process

After a significant data drift event (seasonal shift, major product line change), persona boundaries may shift. To re-label:

1. Query `segment_persona_profiles` after re-training
2. Review the aggregate metrics for each `centroid_id`
3. Update the `CASE` expression thresholds in `segment_persona_profiles.sqlx`
4. Re-run the Dataform pipeline to propagate updated labels

---

## 15. Supply Chain Diagnostic

### `return_logistics_analysis` — How to Use

This view enables a **root-cause drilldown** on return behavior by intersecting cluster identity with supply chain attributes:

```sql
-- Which cluster × product category combinations have return rates above 30%?
SELECT
  persona_label,
  product_category,
  dc_name,
  return_rate_pct,
  returned_revenue_usd,
  avg_transit_time_hours
FROM `project.thelook_dataform.return_logistics_analysis`
WHERE return_rate_pct > 30
ORDER BY returned_revenue_usd DESC;
```

### Example Diagnostic Findings

| Finding | Metric | Recommended Action |
|---|---|---|
| Cluster 2 (Big Spenders) + Men's Pants from Memphis DC = 44% returns | `return_rate_pct = 44` | Audit sizing data for Memphis DC men's inventory |
| Long transit cluster customers return 2× more than short transit | `avg_transit_time_hours > 120` correlates with `return_rate_pct` | Investigate carrier damage; add packaging improvements |
| Window Shoppers have the highest cancel rate but lowest return rate | High `cancel_rate`, low `return_rate` | They're not buying to return — they're genuinely undecided |

---

## 16. Dataform Workflow Orchestration

### How Dataform Resolves Dependencies

Dataform reads every `ref()` call in every `.sqlx` file, constructs a **Directed Acyclic Graph (DAG)** of dependencies, and determines a valid topological execution order. This means:

- If `fct_customer_features` depends on `int_customer_order_facts`, Dataform guarantees the intermediate model runs first
- If only `stg_orders` has changed, Dataform can selectively re-run only the affected downstream chain
- Circular dependencies are detected at compile time and surfaced as errors

### Execution Order

```
1.  thelook_sources      (declarations — no SQL executed)
2.  stg_*               (6 staging views — run in parallel)
3.  int_customer_order_facts
4.  int_customer_session_facts
5.  fct_customer_features
6.  customer_segmentation_model   (BQML training — longest step, ~2-5 min)
7.  customer_segment_predictions
8.  segment_persona_profiles
9.  return_logistics_analysis
10. model_evaluation
```

Steps 2, 8, 9, and 10 run in parallel where dependencies allow.

### Incremental vs. Full Refresh

All mart and ML tables use `type: "table"` (full refresh on every run). For production deployments with very large datasets, consider:

```sql
config {
  type: "incremental",
  uniqueKey: ["user_id"],
  updatePartitionFilter: "cohort_date = CURRENT_DATE()"
}

-- In the query body, add:
${when(incremental(), "WHERE cohort_date = CURRENT_DATE()")}
```

This would only update customers with activity since the last run rather than reprocessing the full history.

---

## 17. Data Quality Assertions

Dataform supports inline data quality checks via the `assertions` config block. Failed assertions are written to `thelook_dataform_assertions` and cause the pipeline run to be flagged as failed without blocking downstream steps (unless `dependOnDependencyAssertions: true` is set).

### Assertions in `fct_customer_features`

```sql
assertions: {
  nonNull:   ["user_id", "recency_days", "frequency", "monetary_total_usd"],
  rowConditions: [
    "recency_days      >= 0",
    "frequency         >= 1",
    "monetary_total_usd > 0",
    "return_rate BETWEEN 0 AND 1"
  ]
}
```

### What Each Assertion Catches

| Assertion | What It Prevents |
|---|---|
| `user_id IS NOT NULL` | Orphaned feature rows with no customer identity |
| `recency_days >= 0` | Negative recency values from future-dated orders (data corruption) |
| `frequency >= 1` | Customers with zero orders slipping through the min_orders_threshold filter |
| `monetary_total_usd > 0` | Zero-dollar customers caused by fully-refunded orders not properly filtered |
| `return_rate BETWEEN 0 AND 1` | Division errors or NULL propagation in return rate calculation |

### Querying Assertion Results

```sql
SELECT * FROM `project.thelook_dataform_assertions.fct_customer_features_assertions`
WHERE assertion_name != 'PASS'
ORDER BY run_date DESC;
```

---

## 18. Deployment Guide

### Step 1 — Fork / Clone Repository

```bash
git clone https://github.com/your-org/customer-segmentation-gcp.git
cd customer-segmentation-gcp
```

### Step 2 — Update Configuration

Edit `workflow_settings.yaml`:
```yaml
defaultProject: your-actual-gcp-project-id   # Replace this
defaultLocation: US                            # Match your BigQuery region
```

Edit `dataform.json`:
```json
{
  "defaultDatabase": "your-actual-gcp-project-id"
}
```

### Step 3 — Create Dataform Repository in GCP Console

```
Google Cloud Console
  → BigQuery Studio
  → Dataform (left sidebar)
  → Create Repository
    → Name: customer-segmentation-gcp
    → Region: US (match workflow_settings.yaml)
    → Git: Link to your GitHub/Cloud Source Repositories fork
  → Create Workspace
    → Name: development
```

### Step 4 — Create BigQuery Datasets

```bash
export PROJECT_ID="your-gcp-project-id"

for DATASET in thelook_staging thelook_intermediate thelook_dataform thelook_dataform_assertions; do
  bq mk --dataset --location=US ${PROJECT_ID}:${DATASET}
done
```

### Step 5 — Validate Compilation

```bash
# Install dependencies
dataform install

# Compile and check for errors
dataform compile

# Expected output: 20 actions compiled successfully
```

### Step 6 — Execute the Pipeline

```bash
# Full pipeline run
dataform run

# Dry run — shows what would execute without running
dataform run --dry-run

# Run specific action and all dependencies
dataform run --actions=fct_customer_features

# Run ML training only (after feature table exists)
dataform run --actions=customer_segmentation_model,customer_segment_predictions
```

### Step 7 — Validate Output

```sql
-- Confirm feature table was populated
SELECT COUNT(*) AS customer_count FROM `project.thelook_dataform.fct_customer_features`;

-- Check cluster distribution
SELECT centroid_id, COUNT(*) AS customer_count
FROM `project.thelook_dataform.customer_segment_predictions`
GROUP BY centroid_id ORDER BY centroid_id;

-- Review persona profiles
SELECT persona_label, customer_count, pct_of_total,
       avg_lifetime_value_usd, avg_return_rate_pct
FROM `project.thelook_dataform.segment_persona_profiles`
ORDER BY avg_lifetime_value_usd DESC;

-- Check model quality
SELECT davies_bouldin_index, within_cluster_sum_squares
FROM `project.thelook_dataform.model_evaluation`;
```

---

## 19. Running the Pipeline

### Full Run (All Actions)

```bash
dataform run
```

Executes all 20 actions in dependency order. Typical runtime: 8–15 minutes (dominated by BQML training).

### Selective Runs

```bash
# Rerun only staging layer (after source schema change)
dataform run --tags=staging

# Rerun only ML components (after k tuning)
dataform run --tags=ml

# Rerun specific file
dataform run --actions=fct_customer_features

# Rerun with custom vars
dataform run --vars=clustering_k=6,min_orders_threshold=3
```

### Dry Run (Validation Only)

```bash
dataform run --dry-run
# Outputs: list of actions that would execute, with their SQL
```

### Compile Only (Syntax Check)

```bash
dataform compile
# Resolves all ref() calls, checks SQLX syntax, validates dependency graph
```

---

## 20. Scheduling & Automation

### Dataform Workflow Configuration (GCP Console)

In the Dataform UI, create a **Workflow Configuration**:

```
Dataform → Workflow Configurations → Create Configuration
  → Name: daily-segmentation-refresh
  → Repository: customer-segmentation-gcp
  → Git branch: main
  → Actions: Run all actions
  → Schedule: 0 2 * * *   (daily at 02:00 UTC)
  → Service Account: dataform-sa@project.iam.gserviceaccount.com
```

### Recommended Schedules

| Schedule | Cron | Use Case |
|---|---|---|
| Daily full refresh | `0 2 * * *` | Standard production cadence |
| Weekly ML retrain | `0 3 * * 1` | Retrain model every Monday; lower cost |
| Monthly k-tuning | `0 4 1 * *` | Run elbow analysis once a month |

### Cloud Scheduler + Cloud Workflows (Advanced)

For more complex orchestration (e.g., run only if new orders exist, alert on assertion failures):

```yaml
# cloud-workflow.yaml
main:
  steps:
    - trigger_dataform:
        call: http.post
        args:
          url: https://dataform.googleapis.com/v1beta1/projects/${PROJECT}/locations/US/repositories/customer-segmentation-gcp/compilationResults
          auth:
            type: OAuth2
        result: compile_result
    - create_workflow_invocation:
        call: http.post
        args:
          url: https://dataform.googleapis.com/v1beta1/${compile_result.body.name}:invoke
          auth:
            type: OAuth2
```

---

## 21. BI Integration

### Connecting Looker Studio

1. Open [lookerstudio.google.com](https://lookerstudio.google.com)
2. Create New Report → Add Data Source → BigQuery
3. Select Project → `thelook_dataform` dataset
4. Recommended views to connect:
   - `segment_persona_profiles` → Cluster summary dashboard
   - `customer_segment_predictions` → Customer-level explorer
   - `return_logistics_analysis` → Supply chain operations dashboard
   - `model_evaluation` → Model quality tracking

### Recommended Dashboard Pages

| Dashboard Page | Data Source | Key Metrics |
|---|---|---|
| Executive Summary | `segment_persona_profiles` | Cluster sizes, LTV by persona, return rates |
| Customer Explorer | `customer_segment_predictions` | Individual customer lookup with cluster context |
| Return Diagnostics | `return_logistics_analysis` | Return rate heatmap by DC × category × cluster |
| Model Health | `model_evaluation` | DBI over time, WCSS trend |
| Logistics Performance | `fct_customer_features` | Prep/transit time distribution, DC distance histogram |

### Sample Looker Studio Calculated Fields

```
# Revenue at Risk (from returns)
returned_revenue_usd / gross_revenue_usd * 100   → "Return Revenue Rate %"

# Net LTV (after returns)
monetary_total_usd * (1 - return_rate)           → "Net Lifetime Value"

# Engagement Score
(session_conversion_rate * 0.7) + ((1 - cancel_rate) * 0.3)  → "Engagement Index"
```

---

## 22. Performance & Cost Considerations

### BigQuery Billing Model

BigQuery charges by **bytes scanned** on each query (on-demand pricing: ~$5/TB scanned). Cost optimization strategies used in this project:

| Strategy | Implementation | Savings |
|---|---|---|
| Table partitioning | `fct_customer_features` partitioned by `DATE(cohort_date)` | Queries filtered by date scan only relevant partitions |
| Table clustering | Clustered by `country`, `age_bucket` | Queries filtered by region/demographic skip non-matching blocks |
| VIEW for staging/intermediate | No storage cost; computation deferred until needed | No repeated scans if views aren't queried |
| BQML standardization | In-model vs. pre-computed | Avoids materializing a separate normalized feature table |

### Estimated Query Costs

| Query | Approx. Data Scanned | Estimated Cost |
|---|---|---|
| Full feature table build | ~2–4 GB | ~$0.01–0.02 |
| BQML model training (k=5) | ~5–10 GB | ~$0.025–0.05 |
| ML.PREDICT on full customer base | ~1–2 GB | ~$0.005–0.01 |
| Persona profiles view | ~500 MB | < $0.003 |
| **Full pipeline run** | **~10–20 GB** | **~$0.05–0.10** |

*Costs based on on-demand pricing as of 2025. BigQuery ML training uses flat-rate compute; actual ML training cost depends on model complexity and compute reservation.*

### Performance Benchmarks

| Step | Approximate Runtime |
|---|---|
| All 6 staging views | < 1 second (views — no execution) |
| int_customer_order_facts | < 1 second (view) |
| fct_customer_features table build | 30–90 seconds |
| BQML K-Means training (k=5, 50K customers) | 2–5 minutes |
| ML.PREDICT (50K customers) | 30–60 seconds |
| Persona profiles | < 5 seconds (view over predictions table) |

---

## 23. Troubleshooting

### Common Errors and Resolutions

---

**Error:** `Table not found: bigquery-public-data.thelook_ecommerce.users`

**Cause:** BigQuery public data is not accessible in your region, or the dataset name has changed.

**Resolution:**
```sql
-- Verify access in BigQuery console:
SELECT COUNT(*) FROM `bigquery-public-data.thelook_ecommerce.users` LIMIT 1;
-- If this fails, ensure BigQuery public data sharing is enabled for your org.
```

---

**Error:** `Dataset thelook_staging not found`

**Cause:** Pre-run dataset creation step was skipped.

**Resolution:**
```bash
bq mk --dataset --location=US your-project:thelook_staging
bq mk --dataset --location=US your-project:thelook_intermediate
bq mk --dataset --location=US your-project:thelook_dataform
```

---

**Error:** `BQML model training failed: Numeric feature contains Inf or NaN values`

**Cause:** Division by zero in feature computation (e.g., `SAFE_DIVIDE` was not used everywhere, or a log transformation was applied to zero).

**Resolution:**
```sql
-- Audit the feature table for problematic rows:
SELECT user_id, avg_distance_to_nearest_dc_miles, avg_item_gross_margin_pct
FROM `project.thelook_dataform.fct_customer_features`
WHERE
  IS_NAN(avg_distance_to_nearest_dc_miles)
  OR IS_INF(avg_distance_to_nearest_dc_miles)
  OR avg_item_gross_margin_pct IS NULL;
```
Ensure all divisions use `SAFE_DIVIDE()` and all `COALESCE(..., 0.0)` guards are in place.

---

**Error:** `Dataform compile: Cannot find module 'includes/haversine'`

**Cause:** JavaScript `require()` path is case-sensitive on Linux-based Dataform runners.

**Resolution:**
```javascript
// Correct (matches actual filename):
const { haversineDistanceMiles } = require("includes/haversine");
// NOT: require("includes/Haversine") or require("./includes/haversine")
```

---

**Error:** `ML training: All points assigned to one cluster`

**Cause:** Feature standardization was not applied, and one feature (e.g., `monetary_total_usd`) completely dominates the distance metric.

**Resolution:** Ensure `standardize_features = TRUE` is set in the model OPTIONS. If already set, check for extreme outliers (customers with `monetary_total_usd > 100,000`) that pull centroids toward them.

---

**Error:** `Assertion failures in fct_customer_features`

**Cause:** Data quality check failed (e.g., `return_rate > 1.0` found).

**Resolution:**
```sql
-- Find the offending rows:
SELECT user_id, total_items_returned, total_items_purchased, return_rate
FROM `project.thelook_dataform.fct_customer_features`
WHERE return_rate > 1.0 OR return_rate < 0.0;
```
Common cause: a cancelled order that was also marked as returned, causing double-counting. Add a deduplication step in `stg_order_items`.

---

**Warning:** `Davies-Bouldin Index is above 2.5`

**Cause:** Clusters overlap significantly — k may be too high, or features may not carry enough discriminatory signal.

**Resolution:**
1. Try reducing k: `dataform run --vars=clustering_k=3`
2. Review feature correlation: if `monetary_total_usd` and `avg_order_value_usd` are near-perfectly correlated, one should be dropped
3. Add more discriminatory features (e.g., product brand preference, device type)

---

## 24. Glossary

| Term | Definition |
|---|---|
| **BigQuery ML (BQML)** | A feature of Google BigQuery that allows training and running ML models using standard SQL syntax, entirely within the warehouse |
| **Centroid** | The geometric mean of all data points assigned to a cluster; the "center of gravity" of a K-Means segment |
| **Clustering (table)** | A BigQuery storage optimization that physically co-locates rows sharing the same value of specified columns, reducing bytes scanned for filtered queries |
| **Davies-Bouldin Index** | A clustering evaluation metric (lower = better) that measures the ratio of within-cluster scatter to between-cluster separation |
| **Dataform** | Google Cloud's warehouse-native transformation orchestrator; manages `.sqlx` files, dependency graphs, CI/CD, and scheduled runs inside BigQuery |
| **ELT** | Extract, Load, Transform — a modern data architecture where raw data is loaded directly into the warehouse before transformation, using the warehouse's own compute |
| **ETL** | Extract, Transform, Load — traditional approach where data is transformed in an external system before loading into the warehouse |
| **Euclidean Distance** | The straight-line distance between two points in n-dimensional space: `√(Σ(xᵢ - yᵢ)²)` |
| **Haversine Formula** | A trigonometric equation for computing great-circle distance between two GPS coordinates on a sphere |
| **K-Means** | An unsupervised ML algorithm that partitions n observations into k clusters by minimizing within-cluster variance |
| **KMEANS++** | An improved K-Means initialization strategy that places initial centroids far apart, improving convergence speed and cluster quality |
| **Materialization** | How Dataform persists a SQLX node: `view` (no storage, computed on demand), `table` (physically stored, full refresh), `incremental` (append/update only changed rows) |
| **Partitioning (table)** | A BigQuery storage feature that divides a table by a date/integer column, enabling query pruning to scan only the relevant time window |
| **Persona** | A human-readable label assigned to a cluster after interpreting its statistical profile; used for communicating segment identity to non-technical stakeholders |
| **RFM** | Recency, Frequency, Monetary — the three foundational dimensions of customer value analysis |
| **ref()** | Dataform's function for referencing another SQLX node; resolves to the correct `project.dataset.table` path and registers the dependency in the DAG |
| **SAFE_DIVIDE** | BigQuery function that returns NULL instead of throwing a division-by-zero error |
| **SQLX** | Dataform's extended SQL format that adds `config {}` blocks for metadata, `js {}` blocks for JavaScript, and `${ref()}` interpolation for dependency resolution |
| **Standardization (Z-score)** | Feature scaling method: `(x - μ) / σ` — transforms each feature to have mean 0 and standard deviation 1, ensuring equal weight in distance calculations |
| **Unsupervised Learning** | ML approach where the algorithm discovers patterns without labeled training data; K-Means is unsupervised because no "correct" cluster assignments are provided |
| **Vertex AI Model Registry** | Google Cloud's centralized model management service for versioning, governance, and serving of trained ML models |
| **WCSS** | Within-Cluster Sum of Squares — the sum of squared distances from each point to its assigned centroid; the value K-Means minimizes; used in elbow method |

---

*Documentation version: 1.0 | Last updated: 2026-05-01 | Project: E-Commerce Customer Segmentation via Native ML (GCP)*
