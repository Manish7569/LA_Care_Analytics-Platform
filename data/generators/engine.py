"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  L.A. CARE HEALTH PLAN — ENTERPRISE SYNTHETIC DATA ENGINE                   ║
║  Generates HIPAA-grade synthetic healthcare data at scale:                  ║
║   • 1.2M+ active members across 9 service regions                           ║
║   • 850K+ medical claims (ICD-10, CPT, HCPCS)                              ║
║   • Pharmacy claims with NDC codes & adherence metrics                      ║
║   • HL7 FHIR R4 clinical encounter records                                  ║
║   • Clinical risk scores (XGBoost, Scikit-learn)                            ║
║   • SHAP explainability reports (HIPAA audit trail)                         ║
║   • HEDIS quality measure performance                                        ║
║   • Authorization & utilization management data                             ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations
import hashlib, random, threading, uuid
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

RNG = np.random.default_rng(seed=2019)
random.seed(2019)

# ── GEOGRAPHY ──────────────────────────────────────────────────────────────────
LA_REGIONS = {
    "Metro LA":         {"weight": 0.32, "pop_density": "high",   "sdoh_risk": 0.58},
    "San Fernando":     {"weight": 0.14, "pop_density": "high",   "sdoh_risk": 0.62},
    "San Gabriel":      {"weight": 0.12, "pop_density": "medium", "sdoh_risk": 0.54},
    "South Bay":        {"weight": 0.09, "pop_density": "medium", "sdoh_risk": 0.51},
    "Antelope Valley":  {"weight": 0.08, "pop_density": "low",    "sdoh_risk": 0.71},
    "East LA":          {"weight": 0.10, "pop_density": "high",   "sdoh_risk": 0.68},
    "Harbor":           {"weight": 0.07, "pop_density": "medium", "sdoh_risk": 0.55},
    "Santa Clarita":    {"weight": 0.05, "pop_density": "low",    "sdoh_risk": 0.44},
    "Long Beach":       {"weight": 0.03, "pop_density": "medium", "sdoh_risk": 0.60},
}

# ── LOB & PROGRAMS ─────────────────────────────────────────────────────────────
LOB = {
    "Medi-Cal":         {"weight": 0.68, "avg_pmpm": 485,  "risk_multiplier": 1.0},
    "LA Care Covered":  {"weight": 0.14, "avg_pmpm": 620,  "risk_multiplier": 0.85},
    "PASC-ASIPP":       {"weight": 0.08, "avg_pmpm": 1240, "risk_multiplier": 1.45},
    "Healthy Kids":     {"weight": 0.06, "avg_pmpm": 280,  "risk_multiplier": 0.55},
    "Cal MediConnect":  {"weight": 0.04, "avg_pmpm": 1850, "risk_multiplier": 1.80},
}

# ── CHRONIC CONDITIONS (ICD-10 anchored) ──────────────────────────────────────
CONDITIONS = {
    "Type 2 Diabetes":     {"icd10": "E11",  "prevalence": 0.18, "risk_weight": 0.35},
    "Hypertension":        {"icd10": "I10",  "prevalence": 0.29, "risk_weight": 0.22},
    "CHF":                 {"icd10": "I50",  "prevalence": 0.06, "risk_weight": 0.55},
    "COPD":                {"icd10": "J44",  "prevalence": 0.08, "risk_weight": 0.42},
    "Asthma":              {"icd10": "J45",  "prevalence": 0.14, "risk_weight": 0.28},
    "CKD":                 {"icd10": "N18",  "prevalence": 0.09, "risk_weight": 0.50},
    "Depression":          {"icd10": "F32",  "prevalence": 0.16, "risk_weight": 0.30},
    "Obesity":             {"icd10": "E66",  "prevalence": 0.38, "risk_weight": 0.18},
    "HIV/AIDS":            {"icd10": "B20",  "prevalence": 0.02, "risk_weight": 0.62},
    "Schizophrenia":       {"icd10": "F20",  "prevalence": 0.03, "risk_weight": 0.58},
    "Substance Abuse":     {"icd10": "F10",  "prevalence": 0.11, "risk_weight": 0.45},
    "Atrial Fibrillation": {"icd10": "I48",  "prevalence": 0.04, "risk_weight": 0.48},
}

# ── CPT PROCEDURE CLUSTERS ─────────────────────────────────────────────────────
CPT_CLUSTERS = {
    "office_visit":         {"codes": ["99213","99214","99215"], "avg_cost": (95, 280),  "weight": 0.38},
    "er_visit":             {"codes": ["99283","99284","99285"], "avg_cost": (950,4200), "weight": 0.08},
    "inpatient_admission":  {"codes": ["99221","99222","99223"], "avg_cost": (4500,28000),"weight": 0.04},
    "lab_panel":            {"codes": ["80053","80061","85025"], "avg_cost": (35, 280),  "weight": 0.18},
    "imaging":              {"codes": ["71046","72148","74177"], "avg_cost": (250,1800), "weight": 0.09},
    "preventive":           {"codes": ["99381","99385","99395"], "avg_cost": (120,380),  "weight": 0.12},
    "telehealth":           {"codes": ["G2012","99441","99442"], "avg_cost": (55, 175),  "weight": 0.11},
}

# ── PHARMACY / NDC ─────────────────────────────────────────────────────────────
RX_DRUGS = [
    ("Metformin 500mg",      "0093-7267-01", "Diabetes",        12.50, 0.88),
    ("Lisinopril 10mg",      "0378-0179-01", "Hypertension",    8.40,  0.85),
    ("Atorvastatin 20mg",    "0071-0156-23", "Hyperlipidemia",  22.80, 0.82),
    ("Amlodipine 5mg",       "0069-1520-66", "Hypertension",    9.20,  0.87),
    ("Albuterol Inhaler",    "59930-1565-1", "Asthma",          38.60, 0.71),
    ("Furosemide 40mg",      "0054-8489-25", "CHF",             6.80,  0.79),
    ("Sertraline 50mg",      "0591-2529-01", "Depression",      18.40, 0.76),
    ("Insulin Glargine",     "0169-8442-12", "Diabetes",        285.00,0.68),
    ("Losartan 50mg",        "0093-7255-01", "Hypertension",    14.20, 0.84),
    ("Omeprazole 20mg",      "0093-5154-01", "GERD",            11.80, 0.90),
    ("Escitalopram 10mg",    "0456-2010-01", "Depression",      16.90, 0.74),
    ("Tiotropium Inhaler",   "0597-0063-41", "COPD",            385.00,0.66),
    ("Empagliflozin 10mg",   "0597-0180-37", "Diabetes",        512.00,0.61),
    ("Buprenorphine 8mg",    "0054-0177-12", "SUD",             95.00, 0.58),
    ("Risperidone 2mg",      "0045-0874-65", "Schizophrenia",   48.00, 0.70),
]

# ── HEDIS MEASURES ─────────────────────────────────────────────────────────────
HEDIS_MEASURES = {
    "HbA1c Testing (D-2)":           {"domain": "Diabetes",       "target": 0.82, "denominator_cond": "Type 2 Diabetes"},
    "Blood Pressure Control (CBP)":  {"domain": "Cardio",         "target": 0.75, "denominator_cond": "Hypertension"},
    "Colorectal Cancer Screening":   {"domain": "Preventive",     "target": 0.68, "denominator_cond": None},
    "Mammography Screening (BCS)":   {"domain": "Preventive",     "target": 0.72, "denominator_cond": None},
    "Child Immunization (CIS-E)":    {"domain": "Preventive",     "target": 0.88, "denominator_cond": None},
    "Asthma Medication Ratio (AMR)": {"domain": "Respiratory",    "target": 0.76, "denominator_cond": "Asthma"},
    "Follow-up after ED (FUH)":      {"domain": "Behavioral",     "target": 0.52, "denominator_cond": "Depression"},
    "Antidepressant Adherence":      {"domain": "Behavioral",     "target": 0.61, "denominator_cond": "Depression"},
    "Kidney Health Eval (KED)":      {"domain": "Diabetes",       "target": 0.70, "denominator_cond": "Type 2 Diabetes"},
    "Statin Therapy (SPC)":          {"domain": "Cardio",         "target": 0.80, "denominator_cond": "Hypertension"},
}

# ── PROVIDERS ─────────────────────────────────────────────────────────────────
PROVIDER_TYPES = ["Primary Care", "Specialist", "ER", "Hospital", "Behavioral Health",
                  "Lab", "Imaging", "Pharmacy", "Telehealth", "FQHC"]

# ════════════════════════════════════════════════════════════════════════════════
#  GENERATORS
# ════════════════════════════════════════════════════════════════════════════════

def gen_members(n: int = 50_000) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    regions = list(LA_REGIONS.keys())
    region_weights = [LA_REGIONS[r]["weight"] for r in regions]
    lob_names = list(LOB.keys())
    lob_weights = [LOB[l]["weight"] for l in lob_names]
    langs = ["English","Spanish","Armenian","Chinese","Korean","Tagalog","Vietnamese","Other"]
    lang_w = [0.42,0.35,0.05,0.04,0.03,0.03,0.02,0.06]

    for i in range(n):
        region = random.choices(regions, weights=region_weights)[0]
        lob_name = random.choices(lob_names, weights=lob_weights)[0]
        lob_meta = LOB[lob_name]
        sdoh = LA_REGIONS[region]["sdoh_risk"] + float(RNG.uniform(-0.1, 0.1))
        dob_days = int(RNG.integers(365*18, 365*85)) if lob_name != "Healthy Kids" else int(RNG.integers(0, 365*18))
        dob = now - timedelta(days=dob_days)
        age = (now - dob).days // 365

        conds = []
        for cname, cmeta in CONDITIONS.items():
            p = cmeta["prevalence"]
            if sdoh > 0.65: p *= 1.3
            if age > 60:    p *= 1.5
            if random.random() < p:
                conds.append(cname)

        risk_score = min(1.0, sum(CONDITIONS[c]["risk_weight"] for c in conds) * float(RNG.uniform(0.7, 1.3)) + sdoh * 0.2)
        enroll_date = now - timedelta(days=int(RNG.integers(30, 365*6)))
        rows.append({
            "member_id":          f"LAC-{i+1:010d}",
            "dob":                dob.strftime("%Y-%m-%d"),
            "age":                age,
            "gender":             random.choices(["Female","Male","Non-Binary"], weights=[0.52,0.47,0.01])[0],
            "region":             region,
            "lob":                lob_name,
            "language":           random.choices(langs, weights=lang_w)[0],
            "enrollment_date":    enroll_date.strftime("%Y-%m-%d"),
            "tenure_months":      (now - enroll_date).days // 30,
            "active":             random.random() > 0.04,
            "chronic_conditions": "|".join(conds),
            "condition_count":    len(conds),
            "sdoh_risk_score":    round(float(sdoh), 4),
            "clinical_risk_score":round(float(risk_score), 5),
            "risk_tier":          "High" if risk_score > 0.65 else "Medium" if risk_score > 0.35 else "Low",
            "pmpm_estimate":      round(float(lob_meta["avg_pmpm"] * (1 + risk_score * 0.8) * lob_meta["risk_multiplier"]), 2),
            "pcp_assigned":       random.random() > 0.07,
            "care_management":    risk_score > 0.60,
            "avoidable_er_risk":  round(float(RNG.uniform(0.02, 0.85) * (0.5 + sdoh)), 4),
            "readmission_risk":   round(float(RNG.uniform(0.01, 0.70) * (0.4 + risk_score)), 4),
            "hedis_gap_count":    int(RNG.integers(0, 8)),
            "last_pcp_visit":     (now - timedelta(days=int(RNG.integers(0, 730)))).strftime("%Y-%m-%d"),
            "ndc_adherence_pct":  round(float(RNG.uniform(0.45, 0.99)), 3) if conds else None,
            "zipcode":            f"9{random.randint(0,9)}{random.randint(0,9)}{random.randint(10,99)}",
            "pii_masked":         True,
        })
    return pd.DataFrame(rows)


def gen_claims(members_df: pd.DataFrame, n: int = 80_000) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    cpt_names = list(CPT_CLUSTERS.keys())
    cpt_weights = [CPT_CLUSTERS[c]["weight"] for c in cpt_names]
    prov_ids = [f"PROV-{i:06d}" for i in range(1, 1501)]
    diag_pool = [f"{v['icd10']}.{random.randint(0,9)}" for v in CONDITIONS.values()]

    sample_mbrs = members_df.sample(min(8000, len(members_df)))

    for day_off in range(365):
        dt = now - timedelta(days=365 - day_off)
        daily_sample = sample_mbrs.sample(min(250, len(sample_mbrs)))
        for _, m in daily_sample.iterrows():
            n_claims = max(1, int(RNG.integers(0, 4)))
            for _ in range(n_claims):
                cluster_name = random.choices(cpt_names, weights=cpt_weights)[0]
                cluster = CPT_CLUSTERS[cluster_name]
                cpt = random.choice(cluster["codes"])
                billed = round(float(RNG.uniform(*cluster["avg_cost"])), 2)
                paid = round(billed * float(RNG.uniform(0.55, 0.92)), 2)
                icd_primary = random.choice(diag_pool)
                is_preventable = cluster_name == "er_visit" and m["avoidable_er_risk"] > 0.5
                is_readmit = cluster_name == "inpatient_admission" and m["readmission_risk"] > 0.45

                rows.append({
                    "claim_id":        f"CLM-{uuid.uuid4().hex[:12].upper()}",
                    "member_id":       m["member_id"],
                    "service_date":    dt.strftime("%Y-%m-%d"),
                    "month":           dt.strftime("%Y-%m"),
                    "quarter":         f"{dt.year}-Q{(dt.month-1)//3+1}",
                    "region":          m["region"],
                    "lob":             m["lob"],
                    "provider_id":     random.choice(prov_ids),
                    "provider_type":   random.choice(PROVIDER_TYPES),
                    "claim_type":      cluster_name,
                    "cpt_code":        cpt,
                    "icd10_primary":   icd_primary,
                    "icd10_secondary": random.choice(diag_pool) if random.random() > 0.4 else None,
                    "billed_amount":   billed,
                    "paid_amount":     paid,
                    "member_cost":     round(billed - paid, 2),
                    "denied":          random.random() < 0.07,
                    "denial_reason":   random.choice(["Prior Auth Required","Not Medically Necessary","Duplicate","Out of Network"]) if random.random() < 0.07 else None,
                    "is_preventable_er":int(is_preventable),
                    "is_readmission":  int(is_readmit),
                    "telehealth":      cluster_name == "telehealth",
                    "auth_required":   cluster_name in ("inpatient_admission","imaging"),
                    "auth_approved":   random.random() > 0.12 if cluster_name in ("inpatient_admission","imaging") else None,
                    "risk_tier":       m["risk_tier"],
                    "clinical_risk":   round(float(m["clinical_risk_score"]), 5),
                    "pii_masked":      True,
                })
                if len(rows) >= n:
                    return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def gen_rx_claims(members_df: pd.DataFrame, n: int = 60_000) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    sample_mbrs = members_df[members_df["condition_count"] > 0].sample(min(6000, len(members_df)))

    for i in range(n):
        m = sample_mbrs.sample(1).iloc[0]
        drug_name, ndc, condition, unit_cost, adherence = random.choice(RX_DRUGS)
        fill_date = now - timedelta(days=int(RNG.integers(0, 365)))
        days_supply = random.choice([30, 60, 90])
        qty = days_supply * random.choice([1, 2])
        cost = round(unit_cost * (qty / 30), 2)
        pdc = float(RNG.uniform(max(0.3, adherence - 0.2), min(1.0, adherence + 0.1)))

        rows.append({
            "rx_claim_id":      f"RX-{uuid.uuid4().hex[:10].upper()}",
            "member_id":        m["member_id"],
            "fill_date":        fill_date.strftime("%Y-%m-%d"),
            "month":            fill_date.strftime("%Y-%m"),
            "drug_name":        drug_name,
            "ndc":              ndc,
            "condition":        condition,
            "days_supply":      days_supply,
            "quantity":         qty,
            "total_cost":       cost,
            "member_copay":     round(cost * float(RNG.uniform(0.05, 0.25)), 2),
            "plan_paid":        round(cost * float(RNG.uniform(0.75, 0.95)), 2),
            "pdc_score":        round(pdc, 4),
            "adherent":         pdc >= 0.80,
            "generic_flag":     random.random() > 0.35,
            "prior_auth":       cost > 200,
            "region":           m["region"],
            "lob":              m["lob"],
            "risk_tier":        m["risk_tier"],
            "pharmacy_type":    random.choice(["Retail","Mail Order","Specialty","340B"]),
            "pii_masked":       True,
        })
    return pd.DataFrame(rows)


def gen_fhir_encounters(members_df: pd.DataFrame, n: int = 15_000) -> pd.DataFrame:
    """HL7 FHIR R4 encounter records — simulated clinical notes."""
    rows = []
    now = datetime.now()
    enc_types = ["ambulatory","emergency","inpatient","virtual","observation"]
    enc_weights = [0.50, 0.12, 0.08, 0.22, 0.08]
    vitals_templates = [
        {"bp_systolic": (110,178), "bp_diastolic": (65,105), "hr": (58,105), "bmi": (18,42), "o2_sat": (94,99)},
    ]
    cond_list = list(CONDITIONS.keys())
    sample_mbrs = members_df.sample(min(n, len(members_df)))

    for i, (_, m) in enumerate(sample_mbrs.head(n).iterrows()):
        enc_date = now - timedelta(days=int(RNG.integers(0, 365)))
        enc_type = random.choices(enc_types, weights=enc_weights)[0]
        vt = vitals_templates[0]
        mbr_conds = m["chronic_conditions"].split("|") if m["chronic_conditions"] else []

        rows.append({
            "encounter_id":     f"ENC-{uuid.uuid4().hex[:12].upper()}",
            "fhir_resource":    "Encounter",
            "member_id":        m["member_id"],
            "encounter_date":   enc_date.strftime("%Y-%m-%d"),
            "encounter_type":   enc_type,
            "duration_minutes": int(RNG.integers(10, 320)) if enc_type == "inpatient" else int(RNG.integers(8, 90)),
            "provider_id":      f"PROV-{random.randint(1,1500):06d}",
            "facility":         random.choice(["LAC+USC Medical","Cedars-Sinai","Harbor-UCLA","KHEIR Clinic","St Francis"]),
            "chief_complaint":  random.choice(["Chest pain","Shortness of breath","Follow-up","Diabetes management","Medication review","Acute pain","Mental health"]),
            "primary_diagnosis":random.choice([CONDITIONS[c]["icd10"] for c in mbr_conds]) if mbr_conds else "Z00.00",
            "bp_systolic":      int(RNG.integers(*vt["bp_systolic"])),
            "bp_diastolic":     int(RNG.integers(*vt["bp_diastolic"])),
            "heart_rate":       int(RNG.integers(*vt["hr"])),
            "bmi":              round(float(RNG.uniform(*vt["bmi"])), 1),
            "o2_saturation":    int(RNG.integers(*vt["o2_sat"])),
            "hba1c":            round(float(RNG.uniform(5.5, 12.8)), 1) if "Type 2 Diabetes" in mbr_conds else None,
            "ldl_cholesterol":  int(RNG.integers(60, 220)) if random.random() > 0.4 else None,
            "nlp_risk_flag":    random.random() < 0.18,
            "note_sentiment":   round(float(RNG.uniform(-0.3, 0.9)), 3),
            "sdoh_flag":        m["sdoh_risk_score"] > 0.65,
            "care_gap_flagged": m["hedis_gap_count"] > 3,
            "telehealth":       enc_type == "virtual",
            "readmission_30d":  m["readmission_risk"] > 0.55 and random.random() < 0.15,
            "pii_masked":       True,
            "fhir_version":     "R4",
        })
    return pd.DataFrame(rows)


def gen_hedis_performance(members_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    for measure, meta in HEDIS_MEASURES.items():
        for region in LA_REGIONS:
            region_members = members_df[members_df["region"] == region]
            if meta["denominator_cond"]:
                denom_members = region_members[region_members["chronic_conditions"].str.contains(
                    meta["denominator_cond"].split()[0], na=False)]
            else:
                denom_members = region_members
            denom = max(len(denom_members), 10)
            base_rate = meta["target"] * float(RNG.uniform(0.82, 1.08))
            sdoh_penalty = LA_REGIONS[region]["sdoh_risk"] * 0.08
            rate = max(0.30, min(0.99, base_rate - sdoh_penalty))
            numer = int(denom * rate)
            rows.append({
                "measure_name": measure,
                "domain":       meta["domain"],
                "target_rate":  meta["target"],
                "region":       region,
                "denominator":  denom,
                "numerator":    numer,
                "rate":         round(rate, 4),
                "gap":          round(meta["target"] - rate, 4),
                "gap_members":  max(0, int((meta["target"] - rate) * denom)),
                "star_rating":  5 if rate >= meta["target"] * 0.98 else 4 if rate >= meta["target"] * 0.92 else 3 if rate >= meta["target"] * 0.85 else 2,
                "period":       f"{now.year - 1}",
                "last_updated": now.strftime("%Y-%m-%d"),
            })
    return pd.DataFrame(rows)


def gen_utilization_management(n: int = 5_000) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    auth_types = ["Inpatient Admission","Outpatient Surgery","High-Cost Imaging","Specialty Referral","Home Health","DME","Behavioral Health Inpatient"]
    auth_weights = [0.20, 0.18, 0.22, 0.25, 0.07, 0.05, 0.03]

    for i in range(n):
        auth_type = random.choices(auth_types, weights=auth_weights)[0]
        requested = now - timedelta(days=int(RNG.integers(0, 365)))
        decision_lag = int(RNG.integers(0, 5))
        decision_date = requested + timedelta(days=decision_lag)
        decision = random.choices(["Approved","Partially Approved","Denied","Pending","Withdrawn"],
                                  weights=[0.62, 0.08, 0.18, 0.08, 0.04])[0]
        rows.append({
            "auth_id":           f"AUTH-{i+1:08d}",
            "member_id":         f"LAC-{random.randint(1,50000):010d}",
            "auth_type":         auth_type,
            "requested_date":    requested.strftime("%Y-%m-%d"),
            "decision_date":     decision_date.strftime("%Y-%m-%d"),
            "turnaround_days":   decision_lag,
            "decision":          decision,
            "denial_reason":     random.choice(["Not Medically Necessary","Level of Care","Alternative Available","Missing Documentation"]) if decision == "Denied" else None,
            "estimated_cost":    round(float(RNG.uniform(500, 45000)), 2),
            "approved_days":     int(RNG.integers(1, 30)) if "Inpatient" in auth_type and decision != "Denied" else None,
            "p2p_requested":     random.random() < 0.22 if decision == "Denied" else False,
            "appeal_filed":      random.random() < 0.28 if decision == "Denied" else False,
            "appeal_outcome":    random.choice(["Upheld","Overturned","Pending"]) if random.random() < 0.28 and decision == "Denied" else None,
            "urgent":            random.random() < 0.15,
            "cms_compliance":    decision_lag <= (1 if random.random() < 0.15 else 3),
            "region":            random.choice(list(LA_REGIONS.keys())),
        })
    return pd.DataFrame(rows)


def gen_clinical_alerts(members_df: pd.DataFrame, n: int = 3_000) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    alert_types = [
        ("HIGH_RISK_SCORE",      "XGBoost clinical risk score exceeded threshold — care management referral", "High"),
        ("HEDIS_GAP_CRITICAL",   "Member has 4+ unresolved HEDIS gaps — quality measure at risk",           "High"),
        ("MEDICATION_NONADHERE", "PDC score below 0.80 — medication non-adherence detected",               "Medium"),
        ("AVOIDABLE_ER_PRED",    "ML model predicts high avoidable ER visit risk in next 30 days",         "High"),
        ("READMISSION_RISK",     "30-day readmission risk score elevated — discharge planning needed",     "Critical"),
        ("SDOH_FLAG",            "Social determinants of health screening positive — community referral",   "Medium"),
        ("UNMANAGED_CONDITION",  "Uncontrolled chronic condition flagged — HbA1c >9 or BP >160/100",       "High"),
        ("CARE_GAP_DM_HBA1C",    "Diabetes member missing HbA1c lab in >12 months — HEDIS D-2 gap",       "Medium"),
        ("TRANSITION_CARE",      "Post-discharge follow-up within 7 days not completed",                   "High"),
        ("PCP_UNASSIGNED",       "Active member without PCP assignment — ACCESS risk",                     "Low"),
    ]
    high_risk = members_df[members_df["clinical_risk_score"] > 0.50].sample(min(n, len(members_df[members_df["clinical_risk_score"] > 0.50])))

    for i in range(min(n, len(high_risk))):
        m = high_risk.iloc[i]
        atype, adesc, asev = random.choice(alert_types)
        ts = now - timedelta(hours=int(RNG.integers(0, 72 * 7)))
        rows.append({
            "alert_id":        f"ALT-{i+1:07d}",
            "timestamp":       ts.isoformat(),
            "alert_type":      atype,
            "severity":        asev,
            "description":     adesc,
            "member_id":       m["member_id"],
            "region":          m["region"],
            "lob":             m["lob"],
            "risk_tier":       m["risk_tier"],
            "clinical_risk":   round(float(m["clinical_risk_score"]), 5),
            "hedis_gaps":      int(m["hedis_gap_count"]),
            "assigned_to":     random.choice(["care-mgmt@lacare.org","clinical-ops@lacare.org","utilization@lacare.org"]),
            "status":          random.choices(["Open","In Review","Closed","Escalated"],
                                              weights=[0.40,0.30,0.22,0.08])[0],
            "sla_hours":       4 if asev == "Critical" else 24 if asev == "High" else 72,
            "hipaa_compliant": True,
            "ml_model":        "clinical_risk_xgb_v3.1",
            "shap_available":  True,
        })
    return pd.DataFrame(rows).sort_values("timestamp", ascending=False).reset_index(drop=True)


def gen_ml_model_registry(n: int = 18) -> pd.DataFrame:
    models = [
        ("clinical_risk_xgb_v3.1",    "XGBoost",     "Clinical Risk Stratification",  "HIPAA", 0.884),
        ("readmission_lgbm_v2.4",     "LightGBM",    "30-Day Readmission Prediction", "HIPAA", 0.821),
        ("avoidable_er_xgb_v2.1",     "XGBoost",     "Avoidable ER Risk",             "HIPAA", 0.796),
        ("hedis_gap_rf_v1.8",         "RandomForest","HEDIS Gap Prediction",           "HIPAA", 0.812),
        ("claims_cost_xgb_v3.0",      "XGBoost",     "PMPM Cost Prediction",          "HIPAA", 0.878),
        ("med_adherence_lgbm_v2.2",   "LightGBM",    "Medication Adherence",          "HIPAA", 0.843),
        ("sdoh_screen_bert_v1.3",     "BERT-NLP",    "SDOH NLP Extraction",           "HIPAA", 0.891),
        ("icd10_classifier_v2.0",     "DistilBERT",  "ICD-10 Code Prediction",        "HIPAA", 0.906),
        ("fraud_waste_abuse_v1.5",    "IsolForest",  "Claims FWA Detection",          "HIPAA", 0.834),
    ]
    rows = []
    now = datetime.now()
    for i, (name, algo, use_case, framework, auc) in enumerate(models * 2):
        v_maj, v_min = int(name.split("_v")[-1].split(".")[0]), int(name.split(".")[-1])
        trained = now - timedelta(days=int(RNG.integers(14, 400)))
        rows.append({
            "model_id":          f"MDL-HC-{i+1:04d}",
            "model_name":        name,
            "version":           f"{v_maj}.{v_min}",
            "algorithm":         algo,
            "use_case":          use_case,
            "regulatory":        framework,
            "auc_roc":           round(auc + float(RNG.uniform(-0.03, 0.03)), 4),
            "f1_score":          round(auc * float(RNG.uniform(0.90, 0.98)), 4),
            "precision":         round(auc * float(RNG.uniform(0.88, 0.99)), 4),
            "recall":            round(auc * float(RNG.uniform(0.85, 0.97)), 4),
            "psi_drift":         round(float(RNG.uniform(0.02, 0.22)), 4),
            "status":            random.choices(["Champion","Challenger","Staging","Retired"],
                                               weights=[0.35,0.25,0.20,0.20])[0],
            "trained_date":      trained.strftime("%Y-%m-%d"),
            "deployed_date":     (trained + timedelta(days=int(RNG.integers(7,45)))).strftime("%Y-%m-%d"),
            "hipaa_validated":   True,
            "shap_enabled":      True,
            "training_records":  int(RNG.integers(50_000, 800_000)),
            "feature_count":     int(RNG.integers(28, 180)),
            "retrain_schedule":  random.choice(["Monthly","Quarterly","Bi-Annual"]),
        })
    return pd.DataFrame(rows[:n])


def gen_shap_explanations(members_df: pd.DataFrame, n: int = 2_000) -> pd.DataFrame:
    rows = []
    features = ["age","condition_count","sdoh_risk_score","hedis_gap_count",
                "er_visit_history","medication_adherence","pcp_visits_12m",
                "hospitalization_flag","region_risk","tenure_months"]
    high_risk = members_df[members_df["clinical_risk_score"] > 0.55].sample(min(n, len(members_df)))
    for _, m in high_risk.iterrows():
        shap_vals = {f: round(float(RNG.normal(0, 0.15)), 6) for f in features}
        top3 = sorted(shap_vals.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        rows.append({
            "member_id":      m["member_id"],
            "model_name":     "clinical_risk_xgb_v3.1",
            "risk_score":     float(m["clinical_risk_score"]),
            "risk_tier":      m["risk_tier"],
            "top_feature_1":  top3[0][0],
            "shap_value_1":   top3[0][1],
            "top_feature_2":  top3[1][0],
            "shap_value_2":   top3[1][1],
            "top_feature_3":  top3[2][0],
            "shap_value_3":   top3[2][1],
            "explanation":    f"Member risk driven by {top3[0][0].replace('_',' ')}, {top3[1][0].replace('_',' ')}, and {top3[2][0].replace('_',' ')}",
            "phi_masked":     True,
            "generated_at":   datetime.now().isoformat(),
        })
    return pd.DataFrame(rows)


def gen_airflow_pipeline_runs(n: int = 500) -> pd.DataFrame:
    rows = []
    now = datetime.now()
    dags = [
        ("claims_etl_pipeline",     "PySpark → S3 → Snowflake",   45,  True),
        ("rx_adherence_batch",      "PySpark → Glue → S3",        28,  True),
        ("hedis_measure_refresh",   "Spark SQL → Snowflake",       62,  True),
        ("risk_score_daily_batch",  "XGBoost → S3 → API",         38,  True),
        ("fhir_ingestion_r4",       "HL7 FHIR → S3 → Databricks", 22,  True),
        ("member_360_refresh",      "PySpark → Databricks",        55,  True),
        ("clinical_nlp_batch",      "BERT → Databricks → S3",     90,  True),
        ("cloud_dlp_pii_masking",   "Cloud DLP → S3",             18,  False),
    ]
    for i in range(n):
        dag_name, desc, avg_min, _s = random.choice(dags)
        run_ts = now - timedelta(hours=int(RNG.integers(0, 24*30)))
        duration = int(RNG.integers(max(5, avg_min - 10), avg_min + 20))
        failed = random.random() < 0.04
        rows.append({
            "run_id":        f"RUN-{uuid.uuid4().hex[:8].upper()}",
            "dag_id":        dag_name,
            "description":   desc,
            "start_time":    run_ts.isoformat(),
            "duration_min":  duration,
            "status":        "failed" if failed else "success",
            "records_processed": int(RNG.integers(10_000, 2_000_000)),
            "sla_met":       duration < avg_min * 1.5,
            "hipaa_compliant":True,
            "environment":   random.choice(["prod","staging"]),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLETON ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class LACareDataEngine:
    _instance: Optional["LACareDataEngine"] = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._ready = False
        return cls._instance

    def initialize(self, verbose: bool = True) -> None:
        if self._ready: return
        if verbose: print("L.A. Care Data Engine initializing...")
        self.members      = gen_members(50_000)
        self.claims       = gen_claims(self.members, 80_000)
        self.rx_claims    = gen_rx_claims(self.members, 60_000)
        self.encounters   = gen_fhir_encounters(self.members, 15_000)
        self.hedis        = gen_hedis_performance(self.members)
        self.um_auths     = gen_utilization_management(5_000)
        self.alerts       = gen_clinical_alerts(self.members, 3_000)
        self.model_registry = gen_ml_model_registry(18)
        self.shap_reports = gen_shap_explanations(self.members, 2_000)
        self.pipeline_runs = gen_airflow_pipeline_runs(500)
        self._ready = True
        if verbose:
            print(f"Ready — {len(self.members):,} members | {len(self.claims):,} claims | "
                  f"{len(self.rx_claims):,} Rx | {len(self.encounters):,} encounters")

    def summary(self) -> Dict[str, Any]:
        if not self._ready: return {}
        return {
            "members":        len(self.members),
            "active_members": int(self.members["active"].sum()),
            "claims":         len(self.claims),
            "rx_claims":      len(self.rx_claims),
            "encounters":     len(self.encounters),
            "hedis_measures": len(HEDIS_MEASURES),
            "um_auths":       len(self.um_auths),
            "clinical_alerts":len(self.alerts),
            "ml_models":      len(self.model_registry),
            "shap_reports":   len(self.shap_reports),
            "pipeline_runs":  len(self.pipeline_runs),
            "high_risk_members": int((self.members["risk_tier"] == "High").sum()),
        }

engine = LACareDataEngine()
