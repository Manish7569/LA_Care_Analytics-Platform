# 🏥 L.A. Care Health Plan — AI Clinical Intelligence Platform v1.0

> *"I architected and delivered L.A. Care's enterprise AI Clinical Intelligence Platform — a HIPAA-compliant, production-grade healthcare analytics system processing data for 1.2M+ active members across 9 service regions. The platform integrates XGBoost clinical risk stratification, BERT-based NLP for SDOH extraction, HL7 FHIR R4 clinical encounter processing, and real-time HEDIS quality measure tracking."*

---

## 🏗️ Architecture

```
Ingestion     │ HL7 FHIR R4 APIs · X12 5010 · PostgreSQL · Claims feeds
Streaming     │ Apache Kafka · Azure Event Hubs · Real-time eligibility
ETL           │ PySpark · AWS Glue · Azure Databricks · Apache Airflow (DAGs)
Storage       │ Amazon S3 Data Lake · Snowflake · Delta Lake
ML Models     │ XGBoost · LightGBM · Scikit-learn · BERT NLP · SHAP
Privacy       │ GCP Cloud DLP (PII/PHI masking) · AWS IAM · HIPAA guardrails
API           │ FastAPI microservices · REST · OpenAPI 3.0
Dashboard     │ Vanilla HTML/CSS/JS · Chart.js · Icon sidebar · Bento grid
Infra         │ Docker · Kubernetes/EKS · Terraform · GitHub Actions
Observability │ Prometheus · Grafana · AWS CloudWatch · PyTest audit
```

---

## 🤖 Clinical AI Capabilities

| Model | Algorithm | Use Case | AUC-ROC | HIPAA |
|-------|-----------|---------|---------|-------|
| clinical_risk_xgb_v3.1 | XGBoost | Clinical Risk Stratification | 0.884 | ✓ |
| readmission_lgbm_v2.4 | LightGBM | 30-Day Readmission Prediction | 0.821 | ✓ |
| avoidable_er_xgb_v2.1 | XGBoost | Avoidable ER Risk | 0.796 | ✓ |
| sdoh_screen_bert_v1.3 | BERT-NLP | SDOH Extraction from Notes | 0.891 | ✓ |
| icd10_classifier_v2.0 | DistilBERT | ICD-10 Code Prediction | 0.906 | ✓ |
| fraud_waste_abuse_v1.5 | IsolationForest | Claims FWA Detection | 0.834 | ✓ |

---

## 📂 Structure

```
la-care-ai/
├── app/
│   ├── main.py                    ← FastAPI app (19 API endpoints)
│   ├── templates/
│   │   └── dashboard.html         ← Single-page app (icon sidebar, Chart.js, bento grid)
│   └── static/
├── data/generators/
│   └── engine.py                  ← HIPAA synthetic data engine (50K members)
├── infrastructure/
│   ├── docker/                    ← Dockerfile + docker-compose
│   ├── kubernetes/manifests/      ← EKS deployment + HPA
│   └── ci_cd/github-actions.yml   ← Test → ECR → EKS
├── requirements.txt
├── run.py                         ← Launch script
└── README.md
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python run.py
```

**Opens at → http://localhost:8000**  
**API docs → http://localhost:8000/docs**

### Navigate via icon sidebar:
- **OVERVIEW** — KPI mosaic, risk distribution, HEDIS summary
- **MEMBERS** — Clinical risk by region, SDOH, language
- **CLAIMS** — Medical spend, denial rates, avoidable ER
- **Rx** — PDC adherence, drug cost, specialty monitoring
- **HEDIS** — Quality measure performance vs CMS targets
- **FHIR** — HL7 R4 encounter vitals, NLP flags
- **UM** — Prior auth, TAT compliance, appeal outcomes
- **ALERTS** — XGBoost-triggered clinical escalations
- **ML OPS** — Model registry, SHAP explanations
- **PIPES** — Airflow DAG monitoring, pipeline health

---

## 🐳 Docker

```bash
cd infrastructure/docker
docker-compose up --build
# Dashboard: http://localhost:8000
# Grafana:   http://localhost:3000 (admin / LACare2024!)
```

---

## 📊 Synthetic Data (HIPAA-grade, all PHI masked)

| Dataset | Volume | Notes |
|---------|--------|-------|
| Members | 50,000 | 9 regions, 5 LOB, risk-stratified |
| Medical Claims | 80,000 | ICD-10 + CPT coded, 12-month |
| Rx Claims | 60,000 | NDC codes, PDC adherence |
| FHIR Encounters | 15,000 | HL7 R4, vitals, NLP flags |
| HEDIS Measures | 10 measures × 9 regions | Star ratings |
| UM Authorizations | 5,000 | Prior auth, TAT, appeals |
| Clinical Alerts | 3,000 | XGBoost-triggered escalations |
| ML Models | 18 | Champion/Challenger registry |
| Pipeline Runs | 500 | Airflow DAG audit trail |

---

## ⚖️ Compliance

- **HIPAA** — All PHI masked via GCP Cloud DLP; AWS IAM role-based access
- **HL7 FHIR R4** — Clinical encounter data structured to R4 standard
- **X12 5010** — Claims ingestion format compliance
- **HEDIS** — NCQA quality measure framework (10 measures)
- **CMS** — Utilization management TAT compliance

---

## 🎙️ Interview Narrative

*"At L.A. Care Health Plan (Apr 2019–Jul 2021) I served as Python Developer/Data Scientist building the foundation of their enterprise AI analytics platform for 1.2M+ Medi-Cal members.*

*I engineered data ingestion from HL7 FHIR R4 APIs for clinical notes and pharmacy flows, governed by X12 5010 standards, and built PySpark ETL pipelines on AWS Glue to transform multi-terabyte claims datasets. The data landed in Amazon S3 and Snowflake with HIPAA-compliant PII masking via GCP Cloud DLP.*

*The core ML layer used XGBoost and Scikit-learn for clinical risk stratification across the member panel, and BERT-based NLP for extracting SDOH signals from unstructured clinical notes. SHAP explainability reports were generated for every high-risk prediction, enabling transparency in clinical necessity reviews and audit readiness.*

*Operational workflows were automated via Apache Airflow on AWS — scheduling clinical data transformations for downstream NLP and OCR models. A/B testing and rigorous offline evaluation frameworks cut manual model refinement time by 35%. All PHI was masked end-to-end using GCP Cloud DLP, with restricted AWS IAM policies preventing any production data leakage."*

---

**Manish Reddy** — Senior GenAI / AI-ML Engineer  
L.A. Care Health Plan: Apr 2019 – Jul 2021
