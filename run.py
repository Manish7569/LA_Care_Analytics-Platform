#!/usr/bin/env python3
"""L.A. Care AI Clinical Intelligence Platform — Launch Script"""
import uvicorn, os, sys
sys.path.insert(0, os.path.dirname(__file__))

if __name__ == "__main__":
    print("=" * 60)
    print("  L.A. CARE HEALTH PLAN")
    print("  AI Clinical Intelligence Platform v1.0")
    print("  HIPAA · HL7 FHIR R4 · HEDIS · CMS Compliant")
    print("=" * 60)
    print()
    print("  Initializing synthetic data engine…")
    print("  Dashboard → http://localhost:8000")
    print("  API Docs  → http://localhost:8000/docs")
    print()
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False, log_level="warning")
