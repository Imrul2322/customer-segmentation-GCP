# E-Commerce Customer Segmentation via Native ML (GCP)

**Stack:** Google BigQuery · Dataform · BigQuery ML · TheLook eCommerce (public dataset)  
**Paradigm:** ELT — all transformations and ML training execute natively inside BigQuery; no external compute.

---

## Architecture Overview

```
bigquery-public-data.thelook_ecommerce   ← raw source (declared, never modified)
          │
          ▼
  ┌─ thelook_staging ─────────────────────────────┐
  │  stg_users          stg_orders                 │
  │  stg_order_items    stg_inventory_items         │
  │  stg_distribution_centers    stg_events         │
  └───────────────────────────────────────────────┘
          │
          ▼
  ┌─ thelook_intermediate ────────────────────────┐
  │  int_customer_order_facts                      │
  │  int_customer_session_facts                    │
  └───────────────────────────────────────────────┘
          │
          ▼
  ┌─ thelook_dataform (mart + ML) ────────────────┐
  │  fct_customer_features          ← feature eng  │
  │  customer_segmentation_kmeans   ← BQML model   │
  │  customer_segment_predictions   ← ML.PREDICT   │
  │  segment_persona_profiles       ← BI reporting  │
  │  return_logistics_analysis      ← ops insight   │
  │  model_evaluation               ← DBI / elbow   │
  └───────────────────────────────────────────────┘
```

---

## Feature Engineering

`fct_customer_features` computes a 16-dimension feature vector per customer:

| Dimension | Feature | Description |
|---|---|---|
| RFM | `recency_days` | Days since last completed order |
| RFM | `frequency` | Total completed orders |
| RFM | `monetary_total_usd` | Cumulative spend |
| RFM | `avg_order_value_usd` | Mean revenue per order |
| Returns | `return_rate` | Items returned / items purchased |
| Logistics | `avg_prep_time_hours` | `TIMESTAMP_DIFF(shipped_at, created_at, HOUR)` |
| Logistics | `avg_transit_time_hours` | `TIMESTAMP_DIFF(delivered_at, shipped_at, HOUR)` |
| Spatial | `avg_distance_to_nearest_dc_miles` | Haversine distance (customer → fulfilling DC) |
| Product | `unique_categories_purchased` | Category breadth |
| Product | `avg_item_gross_margin_pct` | Premium vs. discount buyer signal |
| Behavior | `total_sessions` | Browse session count |
| Behavior | `session_conversion_rate` | Purchase events / sessions |
| Behavior | `cancel_rate` | Cart abandonment ratio |
| Demo | `age` | Customer age |
| Demo | `gender` | Self-reported gender (one-hot encoded by BQML) |
| Demo | `dominant_traffic_source` | Primary acquisition channel |

### Haversine Distance Formula

The spatial feature uses the great-circle distance formula to measure the vector between each customer's shipping coordinates and the distribution center that fulfilled their orders:

$$d = 2R \cdot \arcsin\!\left(\sqrt{\sin^2\!\left(\frac{\phi_2 - \phi_1}{2}\right) + \cos\phi_1\cos\phi_2\sin^2\!\left(\frac{\lambda_2 - \lambda_1}{2}\right)}\right)$$

Implemented as a reusable JavaScript function in `includes/haversine.js` and referenced via `${haversineDistanceMiles(...)}` in SQLX files.

---

## K-Means Clustering

### Objective Function

$$\arg\min_{S}\;\sum_{i=1}^{k}\sum_{\mathbf{x} \in S_i}\left\|\mathbf{x} - \boldsymbol{\mu}_i\right\|^2$$

where **x** is a customer's normalized 16-dim feature vector and **μᵢ** is the centroid of segment *Sᵢ*.

### Model Configuration

```sql
CREATE OR REPLACE MODEL customer_segmentation_kmeans
OPTIONS (
  model_type           = 'kmeans',
  num_clusters         = 5,           -- configurable via workflow_settings.yaml
  standardize_features = TRUE,        -- Z-score normalization applied automatically
  kmeans_init_method   = 'KMEANS++',  -- smart centroid initialization
  distance_type        = 'EUCLIDEAN',
  model_registry       = 'vertex_ai'  -- registers to Vertex AI Model Registry
)
```

`STANDARDIZE_FEATURES = TRUE` ensures RFM monetary values (0–50,000 USD) do not dominate over normalized rates (0.0–1.0) in Euclidean distance calculations.

### Hyperparameter Tuning — Elbow Method

Run `model_evaluation` view after training with `clustering_k` set to 3, 4, 5, 6, 7 in `workflow_settings.yaml`. Plot `within_cluster_sum_squares` vs. k; choose the inflection point where marginal variance reduction diminishes. Validate with `davies_bouldin_index` (lower = tighter, better-separated clusters).

---

## Discovered Persona Examples

After running `segment_persona_profiles`, clusters typically resolve to business-interpretable archetypes:

| Persona | Signal Pattern | Business Action |
|---|---|---|
| **High-Value Loyalists** | High LTV, low return rate, high frequency | Retention rewards, early access |
| **Big Spenders / High Returners** | High spend, >25% return rate | Sizing guide, fit tool investment |
| **Frequent Budget Shoppers** | High frequency, low AOV | Bundle promotions, loyalty tiers |
| **Lapsed Customers** | Recency > 180 days, low frequency | Win-back email campaigns |
| **Window Shoppers** | High sessions, low conversion, high cancel rate | Retargeting ads, exit-intent offers |

---

## Prerequisites

1. **GCP Project** with BigQuery API enabled.
2. **Dataform API** enabled (`dataform.googleapis.com`).
3. **BigQuery public data** access (automatic in most GCP projects).
4. Service account with roles: `BigQuery Data Editor`, `BigQuery Job User`, `Dataform Editor`.

---

## Setup

### 1. Configure project identity

Edit `workflow_settings.yaml`:
```yaml
defaultProject: your-gcp-project-id   # ← replace
defaultLocation: US                    # ← match your BQ dataset region
```

### 2. Initialize Dataform workspace (GCP Console)

```
BigQuery Studio → Dataform → Create Repository → Link to this repo
```
Or via CLI:
```bash
gcloud dataform repositories create thelook-segmentation \
  --location=us-central1 \
  --project=your-gcp-project-id
```

### 3. Install Dataform CLI (optional local development)

```bash
npm install -g @dataform/cli
dataform install
dataform compile   # validate SQLX syntax
dataform run       # execute full pipeline
```

### 4. Configure workflow execution (automated)

In the Dataform UI, create a **Workflow Configuration** pointing to this repository. Set a schedule (e.g., daily at 02:00 UTC) to retrain the model and refresh predictions automatically.

---

## Tuning k via Workflow Variables

Run the training pipeline multiple times with different k values without code changes:

```bash
dataform run --vars=clustering_k=3
dataform run --vars=clustering_k=5
dataform run --vars=clustering_k=7
```

Query `model_evaluation` after each run and compare `davies_bouldin_index` to select optimal k.

---

## File Structure

```
customer-segmentation-gcp/
├── workflow_settings.yaml                    Dataform project config & vars
├── dataform.json                             Legacy BigQuery warehouse config
├── .gitignore
├── includes/
│   └── haversine.js                          Reusable JS: Haversine distance formula
└── definitions/
    ├── sources/
    │   └── thelook_sources.sqlx              External source declarations
    ├── staging/
    │   ├── stg_users.sqlx
    │   ├── stg_orders.sqlx
    │   ├── stg_order_items.sqlx
    │   ├── stg_inventory_items.sqlx
    │   ├── stg_distribution_centers.sqlx
    │   └── stg_events.sqlx
    ├── intermediate/
    │   ├── int_customer_order_facts.sqlx     Denormalized order-item grain
    │   └── int_customer_session_facts.sqlx   Aggregated clickstream per user
    ├── marts/
    │   └── fct_customer_features.sqlx        16-dim ML feature vector per customer
    └── ml/
        ├── customer_segmentation_model.sqlx  CREATE OR REPLACE MODEL (K-Means)
        ├── customer_segment_predictions.sqlx ML.PREDICT → cluster assignments
        ├── model_evaluation.sqlx             Davies-Bouldin + elbow method
        ├── segment_persona_profiles.sqlx     Cluster summary → persona labels
        └── return_logistics_analysis.sqlx    Return rate by cluster × DC × category
```
