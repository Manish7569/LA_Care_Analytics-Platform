"""
L.A. Care Health Plan — AI Clinical Intelligence Platform
FastAPI Backend — serves JSON API + HTML dashboard
"""
from __future__ import annotations
import json, os, sys
from datetime import datetime
from typing import Any, Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from data.generators.engine import engine

# ── Boot data engine ────────────────────────────────────────────────────────
engine.initialize(verbose=True)

app = FastAPI(
    title="L.A. Care AI Clinical Intelligence Platform",
    version="1.0.0",
    description="HIPAA-compliant AI platform — clinical risk, HEDIS, claims analytics",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Mount static files ───────────────────────────────────────────────────────
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
TMPL_DIR   = os.path.join(os.path.dirname(__file__), "templates")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TMPL_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _j(df_or_dict, orient="records", max_rows=500):
    """Safe JSON serializer."""
    if hasattr(df_or_dict, "to_dict"):
        data = df_or_dict.head(max_rows).to_dict(orient=orient)
    else:
        data = df_or_dict
    return JSONResponse(content=data)


# ════════════════════════════════════════════════════════════════════════════════
#  DASHBOARD — serves the SPA
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    tmpl_path = os.path.join(TMPL_DIR, "dashboard.html")
    with open(tmpl_path, encoding="utf-8") as f:
        return HTMLResponse(f.read())


# ════════════════════════════════════════════════════════════════════════════════
#  API — SUMMARY KPIs
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/summary")
async def summary():
    m = engine.members
    c = engine.claims
    s = engine.summary()
    total_paid = float(c["paid_amount"].sum())
    pmpm = float(m["pmpm_estimate"].mean())
    deny_rate = float((c["denied"] == True).mean() * 100)
    adherent_pct = float(engine.rx_claims["adherent"].mean() * 100)
    hedis_avg = float(engine.hedis["rate"].mean() * 100)
    high_risk_pct = float((m["risk_tier"] == "High").mean() * 100)
    return JSONResponse({
        "total_members":      s["members"],
        "active_members":     s["active_members"],
        "high_risk_members":  s["high_risk_members"],
        "high_risk_pct":      round(high_risk_pct, 1),
        "total_claims":       s["claims"],
        "total_paid_m":       round(total_paid / 1e6, 2),
        "avg_pmpm":           round(pmpm, 2),
        "denial_rate_pct":    round(deny_rate, 2),
        "rx_adherent_pct":    round(adherent_pct, 1),
        "hedis_avg_rate_pct": round(hedis_avg, 1),
        "clinical_alerts":    s["clinical_alerts"],
        "open_alerts":        int((engine.alerts["status"] == "Open").sum()),
        "ml_models":          s["ml_models"],
        "pipeline_runs":      s["pipeline_runs"],
        "last_updated":       datetime.now().isoformat(),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — MEMBERS
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/members/risk-distribution")
async def members_risk_dist():
    dist = engine.members["risk_tier"].value_counts().to_dict()
    by_lob = engine.members.groupby(["lob","risk_tier"]).size().reset_index(name="count")
    by_region = engine.members.groupby("region")["clinical_risk_score"].mean().round(4).to_dict()
    by_condition = engine.members["condition_count"].value_counts().sort_index().to_dict()
    return JSONResponse({
        "risk_distribution":    dist,
        "by_lob":               by_lob.to_dict("records"),
        "avg_risk_by_region":   by_region,
        "condition_count_dist": {str(k): int(v) for k, v in by_condition.items()},
    })

@app.get("/api/members/sdoh")
async def members_sdoh():
    m = engine.members
    by_region = m.groupby("region").agg(
        avg_sdoh=("sdoh_risk_score","mean"),
        avg_risk=("clinical_risk_score","mean"),
        high_risk_count=("risk_tier", lambda x: (x=="High").sum()),
        count=("member_id","count"),
    ).reset_index().round(4)
    lang_dist = m["language"].value_counts().to_dict()
    return JSONResponse({
        "by_region": by_region.to_dict("records"),
        "language_distribution": lang_dist,
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — CLAIMS
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/claims/overview")
async def claims_overview():
    c = engine.claims
    by_type = c.groupby("claim_type").agg(
        count=("claim_id","count"),
        total_paid=("paid_amount","sum"),
        avg_paid=("paid_amount","mean"),
        denied_count=("denied","sum"),
    ).reset_index().round(2)
    monthly = c.groupby("month").agg(
        claims=("claim_id","count"),
        paid=("paid_amount","sum"),
        preventable_er=("is_preventable_er","sum"),
        readmissions=("is_readmission","sum"),
    ).reset_index().sort_values("month").tail(12)
    return JSONResponse({
        "by_type":    by_type.to_dict("records"),
        "monthly":    monthly.to_dict("records"),
        "total_paid_m": round(float(c["paid_amount"].sum()) / 1e6, 2),
        "denial_rate_pct": round(float(c["denied"].mean()) * 100, 2),
        "preventable_er": int(c["is_preventable_er"].sum()),
        "readmissions":   int(c["is_readmission"].sum()),
        "telehealth_pct": round(float(c["telehealth"].mean()) * 100, 1),
    })

@app.get("/api/claims/by-region")
async def claims_by_region():
    by_region = engine.claims.groupby("region").agg(
        claims=("claim_id","count"),
        paid_m=("paid_amount", lambda x: round(x.sum()/1e6, 2)),
        avg_paid=("paid_amount","mean"),
        denial_pct=("denied", lambda x: round(x.mean()*100, 2)),
        preventable_er=("is_preventable_er","sum"),
    ).reset_index()
    return _j(by_region)


# ════════════════════════════════════════════════════════════════════════════════
#  API — PHARMACY
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/rx/overview")
async def rx_overview():
    rx = engine.rx_claims
    by_drug = rx.groupby("drug_name").agg(
        fills=("rx_claim_id","count"),
        total_cost=("total_cost","sum"),
        avg_pdc=("pdc_score","mean"),
        adherent_pct=("adherent", lambda x: round(x.mean()*100,1)),
    ).reset_index().sort_values("total_cost", ascending=False).head(15)
    by_condition = rx.groupby("condition").agg(
        fills=("rx_claim_id","count"),
        total_cost=("total_cost","sum"),
        avg_pdc=("pdc_score","mean"),
    ).reset_index().round(2)
    adherence_by_region = rx.groupby("region")["pdc_score"].mean().round(4).to_dict()
    return JSONResponse({
        "by_drug":               by_drug.to_dict("records"),
        "by_condition":          by_condition.to_dict("records"),
        "adherence_by_region":   adherence_by_region,
        "overall_adherent_pct":  round(float(rx["adherent"].mean()*100), 1),
        "total_rx_cost_m":       round(float(rx["total_cost"].sum())/1e6, 2),
        "specialty_pct":         round(float((rx["pharmacy_type"]=="Specialty").mean()*100), 1),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — HEDIS
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/hedis/performance")
async def hedis_performance():
    h = engine.hedis
    by_measure = h.groupby("measure_name").agg(
        target=("target_rate","mean"),
        achieved=("rate","mean"),
        gap=("gap","mean"),
        gap_members=("gap_members","sum"),
        star_avg=("star_rating","mean"),
    ).reset_index().round(4)
    by_domain = h.groupby("domain").agg(
        target=("target_rate","mean"),
        achieved=("rate","mean"),
        gap_members=("gap_members","sum"),
    ).reset_index().round(4)
    worst = h.nlargest(5,"gap")[["measure_name","region","rate","target_rate","gap","gap_members"]]
    return JSONResponse({
        "by_measure":  by_measure.to_dict("records"),
        "by_domain":   by_domain.to_dict("records"),
        "worst_gaps":  worst.to_dict("records"),
        "overall_rate":round(float(h["rate"].mean()*100),1),
        "measures_at_target": int((h["rate"] >= h["target_rate"]).sum()),
        "total_measures": len(h),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — UTILIZATION MANAGEMENT
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/um/overview")
async def um_overview():
    um = engine.um_auths
    by_type = um.groupby("auth_type").agg(
        total=("auth_id","count"),
        approved=("decision", lambda x: (x=="Approved").sum()),
        denied=("decision",  lambda x: (x=="Denied").sum()),
        avg_tat=("turnaround_days","mean"),
        avg_cost=("estimated_cost","mean"),
    ).reset_index().round(2)
    by_decision = um["decision"].value_counts().to_dict()
    denial_reasons = um[um["decision"]=="Denied"]["denial_reason"].value_counts().to_dict()
    return JSONResponse({
        "by_type":       by_type.to_dict("records"),
        "by_decision":   by_decision,
        "denial_reasons":denial_reasons,
        "avg_tat_days":  round(float(um["turnaround_days"].mean()),2),
        "appeal_rate_pct": round(float(um["appeal_filed"].mean()*100),1),
        "cms_compliance_pct": round(float(um["cms_compliance"].mean()*100),1),
        "urgent_pct":    round(float(um["urgent"].mean()*100),1),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — CLINICAL ALERTS
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/alerts")
async def get_alerts(limit: int = 50):
    alerts = engine.alerts.head(limit)
    by_type = engine.alerts["alert_type"].value_counts().to_dict()
    by_sev = engine.alerts["severity"].value_counts().to_dict()
    return JSONResponse({
        "alerts":      alerts.to_dict("records"),
        "by_type":     by_type,
        "by_severity": by_sev,
        "open_count":  int((engine.alerts["status"]=="Open").sum()),
        "critical_count": int((engine.alerts["severity"]=="Critical").sum()),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — ML MODELS
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/models")
async def get_models():
    return _j(engine.model_registry.sort_values("auc_roc", ascending=False), max_rows=50)

@app.get("/api/models/shap")
async def get_shap(limit: int = 20):
    return _j(engine.shap_reports.head(limit), max_rows=50)


# ════════════════════════════════════════════════════════════════════════════════
#  API — PIPELINE OBSERVABILITY
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/pipelines")
async def get_pipelines():
    pr = engine.pipeline_runs
    by_dag = pr.groupby("dag_id").agg(
        runs=("run_id","count"),
        success_rate=("status", lambda x: round((x=="success").mean()*100,1)),
        avg_duration=("duration_min","mean"),
        avg_records=("records_processed","mean"),
        sla_pct=("sla_met", lambda x: round(x.mean()*100,1)),
    ).reset_index().round(2)
    recent = pr.sort_values("start_time", ascending=False).head(20)
    return JSONResponse({
        "by_dag":       by_dag.to_dict("records"),
        "recent_runs":  recent.to_dict("records"),
        "overall_success_pct": round(float((pr["status"]=="success").mean()*100),1),
        "sla_pct":      round(float(pr["sla_met"].mean()*100),1),
        "total_records_m": round(float(pr["records_processed"].sum())/1e6,1),
    })


# ════════════════════════════════════════════════════════════════════════════════
#  API — ENCOUNTERS (FHIR)
# ════════════════════════════════════════════════════════════════════════════════
@app.get("/api/encounters/overview")
async def encounters_overview():
    e = engine.encounters
    by_type = e.groupby("encounter_type").agg(
        count=("encounter_id","count"),
        avg_duration=("duration_minutes","mean"),
        nlp_flags=("nlp_risk_flag","sum"),
        sdoh_flags=("sdoh_flag","sum"),
        readmit_30d=("readmission_30d","sum"),
    ).reset_index().round(2)
    avg_vitals = {
        "bp_systolic":  round(float(e["bp_systolic"].mean()),1),
        "bp_diastolic": round(float(e["bp_diastolic"].mean()),1),
        "heart_rate":   round(float(e["heart_rate"].mean()),1),
        "bmi":          round(float(e["bmi"].mean()),1),
        "o2_sat":       round(float(e["o2_saturation"].mean()),1),
        "avg_hba1c":    round(float(e["hba1c"].dropna().mean()),2),
    }
    return JSONResponse({
        "by_type":     by_type.to_dict("records"),
        "avg_vitals":  avg_vitals,
        "telehealth_pct": round(float(e["telehealth"].mean()*100),1),
        "sdoh_flag_pct":  round(float(e["sdoh_flag"].mean()*100),1),
        "nlp_flag_pct":   round(float(e["nlp_risk_flag"].mean()*100),1),
        "readmit_30d":    int(e["readmission_30d"].sum()),
        "fhir_version":   "R4",
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
