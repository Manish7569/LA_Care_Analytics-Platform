# 🏥 L.A. Care Health Plan — Clinical Data Platform v1.0

> *"I built L.A. Care's enterprise clinical data platform — a HIPAA-compliant Python/PySpark data engineering system that processed multi-terabyte healthcare datasets for 1.2M+ active Medi-Cal members. The platform ingested HL7 FHIR R4 clinical data, processed X12 5010 EDI claims flows, and operationalized XGBoost/Scikit-learn clinical risk models with SHAP explainability."*

---

## What This Platform Does (Matching Real Responsibilities)

| Responsibility | Implementation |
|----------------|---------------|
| HIPAA-compliant clinical decision support | XGBoost clinical risk scoring + SHAP explainability |
| HL7 FHIR R4 API ingestion | Custom Python scripts → FHIR R4 encounter/observation resources |
| X12 5010 compliance | Claims EDI (837P, 837I, 835) metadata throughout |
| PySpark + AWS Glue ETL | Simulated Glue job metrics, S3 Bronze→Silver pipeline |
| Azure Databricks hybrid cloud | Member 360 pipeline on Databricks |
| Apache Airflow on AWS | 10 clinical DAGs with run history, SLA tracking |
| Snowflake schema optimization | Schema-level query performance + cache metrics |
| XGBoost + Scikit-learn models | 9 models with AUC, HP tuning, A/B testing |
| SHAP explainability | Per-member risk driver reports for care managers |
| A/B testing + offline evaluation | Champion/Challenger framework with lift metrics |
| Hyperparameter tuning (35% savings) | HP trial counts + time saved per model |
| GCP Cloud DLP PHI masking | Full DLP audit trail — 18 PHI types, all pipelines |
| HEDIS quality measures | 10 measures × 9 regions, gap analysis |
| Docker dev/prod parity | Dockerfile + docker-compose included |

---

## 🏗️ Architecture

```
Ingestion  │ HL7 FHIR R4 API (custom Python) · X12 5010 EDI · Eligibility
Streaming  │ Apache Kafka · Azure Event Hubs (hybrid cloud)
ETL        │ PySpark · AWS Glue (Bronze→Silver→Gold) · Spark SQL
Orchestration │ Apache Airflow on AWS (10 clinical DAGs)
Storage    │ Amazon S3 Data Lake · Snowflake · Azure Databricks Delta Lake
ML Models  │ XGBoost · LightGBM · Scikit-learn · TF-IDF+SVM · CNN+OCR
Privacy    │ GCP Cloud DLP (PHI masking) · AWS IAM restricted policies
API        │ FastAPI · REST · OpenAPI 3.0 · JSON
Dashboard  │ HTML/CSS/JS · Chart.js · Tab-panel layout · Space Grotesk font
Infra      │ Docker · Kubernetes/EKS · Terraform · GitHub Actions
```

**NOT an AI platform** — this is 2019–2021 era data engineering and classical ML.

---

## 📊 Dashboard Pages (10 tabs)

| Tab | What it shows |
|-----|--------------|
| **Overview** | KPI bar, claims trend, risk distribution, HEDIS summary, pipeline health |
| **Member Risk** | XGBoost risk by region/LOB, SDOH correlation, language, ICD-10 conditions |
| **Claims & EDI** | X12 5010 mix, CPT spend, denial analysis, regional utilization |
| **Pharmacy / PDC** | NDC-coded drugs, PDC adherence by condition, 340B, mail order |
| **HEDIS Quality** | 10 NCQA measures vs target, gap members, star ratings |
| **FHIR Encounters** | HL7 R4 encounter types, vitals (BP/HbA1c/BMI), NLP/SDOH flags |
| **Utilization Mgmt** | Prior auth decisions, TAT compliance, CMS SLAs, denial reasons |
| **ML Models** | XGBoost/Scikit model registry, HP tuning, A/B testing, SHAP |
| **Data Pipelines** | Airflow DAG runs, AWS Glue jobs, Snowflake schema performance |
| **HIPAA / DLP** | GCP Cloud DLP audit, PHI types masked, pipeline compliance |

---

## 🚀 Run It

```bash
pip install -r requirements.txt
python run.py
```

**Dashboard → http://localhost:8000**  
**API Docs → http://localhost:8000/docs**

---

## 🐳 Docker

```bash
cd infrastructure/docker
docker-compose up --build
```

---

## 📊 Synthetic Data Scale

| Dataset | Volume | Notes |
|---------|--------|-------|
| Members | 50,000 | 9 regions, 5 LOB, HIPAA masked |
| Medical Claims | 80,000 | ICD-10 + CPT + X12 5010 |
| Pharmacy (NDC) | 60,000 | PDC adherence, 340B |
| FHIR R4 Encounters | 15,000 | Vitals, SNOMED, LOINC |
| HEDIS Measures | 10 × 9 regions | NCQA quality framework |
| UM Authorizations | 5,000 | Prior auth decisions |
| ML Models | 9 | Champion/Challenger |
| Airflow DAG Runs | 600 | 10 DAGs, 30-day window |
| Glue ETL Jobs | 400 | S3 Bronze→Silver |
| DLP Scans | 500 | PHI audit trail |
| Snowflake Queries | 200 | Schema performance |

---

## 🎙️ Interview Narrative

*"At L.A. Care Health Plan (Apr 2019–Jul 2021) I was a Python Developer/Data Scientist building clinical data infrastructure for 1.2M+ Medi-Cal members.*

*My core work was HIPAA-compliant data ingestion from HL7 FHIR R4 APIs using custom Python scripts — processing clinical notes and pharmacy flows governed by X12 5010 standards. I built PySpark ETL pipelines on AWS Glue transforming multi-terabyte claims datasets from S3 Bronze to Silver to Gold layers, feeding into Snowflake for executive reporting with optimized schemas that cut query latency significantly.*

*I operationalized Apache Airflow on AWS for 10+ clinical data workflows — scheduling FHIR ingestion, claims ETL, HEDIS measure refresh, NLP/OCR classification, and GCP Cloud DLP PHI masking jobs. The hybrid cloud approach leveraged Azure Databricks for high-volume insurance flows alongside AWS EMR.*

*On the ML side, I built XGBoost and Scikit-learn clinical risk models with SHAP explainability for clinical necessity reviews. My hyperparameter tuning automation reduced manual refinement time by 35%. I ran A/B testing frameworks comparing Champion and Challenger models on holdout sets before promoting to production.*

*HIPAA compliance was enforced end-to-end — GCP Cloud DLP masked 18 PHI identifier types before any model ingestion, with AWS IAM restricted policies on S3 and a 7-year audit trail for all decisions.*"*

---

**Manish Reddy** — Python Developer / Data Scientist  
L.A. Care Health Plan: Apr 2019 – Jul 2021

---

---

## 🤖 POC Extension: What Would Change If AI Was Added Today

> *This section describes a hypothetical AI/LLM upgrade to the same platform — showing what the project would look like if built in 2024 instead of 2019. The actual L.A. Care engagement did NOT include any LLM or agentic components. This is added purely for technical comparison and interview depth.*

---

### What the Original Platform Does (2019–2021)

The original platform is a **classical data engineering + ML system**. Every decision is rule-based or model-score-based:

- A member gets flagged as "High Risk" because XGBoost outputs a score > 0.65
- A HEDIS gap is identified because a SQL query finds no HbA1c lab in the past 12 months
- A claim is denied because it matches a prior auth rule in the UM system
- A care manager reads a SHAP report that says "top driver: condition_count = 3"
- An Airflow DAG runs on a schedule and loads data into Snowflake
- A dashboard shows charts — a human reads them and decides what to do

**Every output is a number, a flag, or a chart. No language. No reasoning. No conversation.**

---

### What Would Be Different With AI Added (2024 POC)

| Layer | Original (2019–2021) | With AI Added (2024 POC) |
|-------|---------------------|--------------------------|
| **Risk Explanation** | SHAP values: `condition_count → +0.31` | LLM reads SHAP + FHIR notes → generates: *"Member's risk is elevated due to 3 uncontrolled chronic conditions — Type 2 Diabetes with HbA1c 9.8, unmanaged hypertension, and recent ER visit. Recommend care management outreach within 48h."* |
| **HEDIS Gap Identification** | SQL finds members missing HbA1c test | LLM + RAG reads the HEDIS D-2 guideline doc + member history → *"Member LAC-0000012345 is missing HbA1c per HEDIS D-2. Last lab was 14 months ago. Suggested outreach: bilingual Spanish call — member's preferred language is Spanish per FHIR record."* |
| **Claims Denial Support** | Rule engine flags: "Not Medically Necessary" | LLM + RAG reads the UM clinical necessity policy → drafts P2P review talking points: *"Per InterQual section 4.2, this inpatient admission qualifies under CHF exacerbation with EF < 35%."* |
| **Pipeline Failure Alert** | Email: "DAG fhir_r4_ingestion_pipeline FAILED at task extract_observations" | LLM reads error log + pipeline history → *"The FHIR ingestion DAG failed because the LAC+USC endpoint returned HTTP 429 (rate limit). This has happened 3 times this week. Recommend adding exponential backoff to the Python ingestion script."* |
| **Regulatory Query** | Engineer runs SQL against Snowflake | Care manager types: *"Which members in East LA are non-adherent to diabetes medication AND missing their HbA1c?"* → LLM + RAG queries data + HEDIS policy and returns a natural language answer with a member list |
| **Care Manager Workflow** | Care manager opens dashboard, reads charts, manually decides who to call | Conversational: *"Show me high-risk members in Antelope Valley with HEDIS gaps not contacted in 30 days, sorted by readmission risk"* → LLM returns ranked list with outreach scripts |
| **Model Monitoring** | PSI chart shows drift value 0.28 | LLM reads PSI + recent claims → *"XGBoost model shows significant population shift (PSI=0.28). Likely caused by telehealth claims increase post-COVID which were rare in training data. Recommend retraining on the last 18 months."* |

---

### What Gets Added Architecturally

```
Original Architecture (2019–2021):
  FHIR R4 → PySpark → S3 → Snowflake → XGBoost score → Dashboard → Human reads

With AI Layer Added (2024 POC):
  FHIR R4 → PySpark → S3 → Snowflake → XGBoost score
                                              ↓
                            LangChain / LangGraph Agents
                                 ↙         ↓         ↘
                        RAG over         LLM         A2A
                        Policy Docs   (Claude/GPT)  Messaging
                        (Pinecone +     Reasoning    between
                         Neo4j)         + Memory     agents
                                              ↓
                            Natural language outputs
                            Conversational interface
                            Automated narrative reports
```

**New components that would be added:**
- **LangGraph orchestration** — 5–7 specialized agents (ClinicalRisk, CareGap, Utilization, Medication, PopulationHealth, RegQuery, Summary)
- **Vector store (Pinecone/FAISS)** — index HEDIS guidelines, UM policies, clinical protocols, Airflow runbooks
- **Graph database (Neo4j)** — member-condition-provider relationship graph for GraphRAG
- **LLM runtime (Amazon Bedrock / Claude)** — reasoning layer on top of existing ML scores
- **Conversational API** — care managers query in natural language instead of reading charts
- **Automated narrative reports** — LLM generates weekly CRO-style risk summaries from the same data

---

### What Does NOT Change

Everything in the original platform remains exactly the same — the AI layer sits **on top of** it, not instead of it:

- FHIR R4 ingestion scripts — unchanged
- PySpark + AWS Glue ETL — unchanged
- Apache Airflow DAGs — unchanged
- S3 data lake + Snowflake schemas — unchanged
- XGBoost / Scikit-learn models — unchanged (LLM reads their outputs, doesn't replace them)
- SHAP explainability — unchanged (LLM translates SHAP values into plain English)
- GCP Cloud DLP HIPAA masking — unchanged, applied before any LLM sees data
- HEDIS measure computation — unchanged (SQL-based, LLM queries the results)
- Hyperparameter tuning / A/B testing — unchanged

---

### Why AI Wasn't Used at L.A. Care (2019–2021)

| Reason | Detail |
|--------|--------|
| **LLMs didn't exist yet** | GPT-3 was released June 2020. ChatGPT wasn't until Nov 2022. LangChain didn't exist until 2022. |
| **Healthcare AI regulation was immature** | No clear FDA/CMS guidance on LLM use in clinical decision support in 2019–2021 |
| **HIPAA + LLM = unsolved problem** | Sending PHI to an external LLM API was a significant compliance risk without a Business Associate Agreement |
| **Cost and latency** | LLM inference in 2021 was expensive and slow — not suitable for batch pipelines processing millions of records |
| **Classical ML was sufficient** | XGBoost + SHAP gave explainable, auditable, HIPAA-compliant outputs that satisfied clinical reviewers without needing LLMs |

---

### The One-Line Summary for Interviews

> *"The original L.A. Care platform used classical ML — XGBoost scores and SHAP values — to flag risk and explain it numerically. If I built it today, I'd add an LLM layer on top so that instead of a care manager reading a SHAP chart, they could ask in plain English: 'Who are my highest risk diabetic members in East LA who are non-adherent to their medication?' — and get a ranked list with outreach recommendations, all grounded in the same underlying data pipeline."*
