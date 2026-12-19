import json
import os
import httpx
import streamlit as st

# ---------------------------------------------------------
# Page Config & Modern Clinical Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="VeriFact | Clinical Factuality Verifier",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
        color: #f8fafc;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
    }
    .claim-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .claim-card.ENTAILED { border-left: 5px solid #10b981; }
    .claim-card.CONTRADICTED { border-left: 5px solid #ef4444; }
    .claim-card.UNSUPPORTED { border-left: 5px solid #f59e0b; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-right: 0.4rem;
    }
    .badge-entailed { background: #d1fae5; color: #065f46; }
    .badge-contradicted { background: #fee2e2; color: #991b1b; }
    .badge-unsupported { background: #fef3c7; color: #92400e; }
    .badge-override { background: #ede9fe; color: #5b21b6; }
    .badge-type { background: #f1f5f9; color: #334155; }
    .claim-text {
        font-size: 1.02rem;
        font-weight: 600;
        color: #0f172a;
        margin-top: 0.45rem;
        margin-bottom: 0.35rem;
    }
    .meta-line {
        font-size: 0.84rem;
        color: #475569;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------
# Demo Presets
# ---------------------------------------------------------
PRESETS = {
    "CABG Post-Op (Dosage & Disposition Errors)": {
        "note_id": "demo_cabg_01",
        "source_note": (
            "68-year-old male admitted post-CABG. Hospital course uncomplicated. "
            "Discharge medications: Aspirin 81mg PO daily, Metoprolol Tartrate 25mg PO BID, "
            "and Atorvastatin 80mg PO at bedtime. Sternal incision healing well. "
            "Discharged to skilled nursing facility (SNF) for short-term rehabilitation."
        ),
        "discharge_summary": (
            "Patient is status post CABG with uncomplicated recovery. Discharged home in stable condition. "
            "Discharge medications: Aspirin 80mg PO daily, Metoprolol Tartrate 25mg PO BID, "
            "and Atorvastatin 80mg PO at bedtime."
        ),
    },
    "Discontinued Medication (Temporal Trap)": {
        "note_id": "demo_temporal_02",
        "source_note": (
            "Day 1: Admitted with acute kidney injury (creatinine 2.8 mg/dL). Home medications "
            "Metformin 500mg PO BID and Ibuprofen 600mg PO TID were immediately discontinued on admission. "
            "Day 3: Renal function improved. Started Glipizide 5mg PO daily and Acetaminophen 500mg PO Q6H PRN. "
            "Discharged home."
        ),
        "discharge_summary": (
            "Admitted for acute kidney injury, now improved. Discharge medications: "
            "Metformin 500mg PO BID and Glipizide 5mg PO daily. Discharged home."
        ),
    },
    "Pneumonia Multi-Section (Frequency & Invented Drug)": {
        "note_id": "demo_pneumonia_03",
        "source_note": (
            "ADMISSION HPI: 64-year-old male with COPD and community-acquired pneumonia presented with hypoxia "
            "requiring 2L nasal cannula oxygen. HOSPITAL COURSE: Treated with IV Ceftriaxone 1g daily and "
            "Azithromycin 500mg daily. Oxygen weaned off by Day 3; saturation 96% on room air. "
            "DISCHARGE PLAN: Transitioned to oral Amoxicillin-Clavulanate 875mg PO BID for 5 days. "
            "Discharged to acute inpatient rehabilitation facility."
        ),
        "discharge_summary": (
            "Admitted with hypoxia, now weaned to room air. Discharge medications: "
            "Amoxicillin-Clavulanate 875mg PO TID for 5 days, plus Albuterol inhaler PRN. "
            "Discharged to acute inpatient rehabilitation facility."
        ),
    },
    "Clean Summary (100% Factual)": {
        "note_id": "demo_clean_04",
        "source_note": (
            "58-year-old male admitted with hypertensive urgency. Initiated on Amlodipine 10mg PO daily "
            "and Losartan 50mg PO daily. Blood pressure stabilized to 126/80 mmHg. Discharged home."
        ),
        "discharge_summary": (
            "Admitted with hypertensive urgency, now stabilized. Discharge medications: "
            "Amlodipine 10mg PO daily and Losartan 50mg PO daily. Discharged home."
        ),
    },
}


def fetch_health(api_url: str):
    try:
        r = httpx.get(f"{api_url.rstrip('/')}/", timeout=2.0)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def _sync_secrets_to_env():
    """Copy Streamlit Cloud secrets into os.environ before importing the pipeline."""
    try:
        for key in ("GROQ_API_KEY", "GROQ_MODEL", "NLI_BACKEND", "LOCAL_NLI_PATH"):
            if key in st.secrets and not os.environ.get(key):
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


@st.cache_resource(show_spinner="Initializing VeriFact engine (Qdrant + embeddings)...")
def load_standalone_engine():
    """Load the verification pipeline in-process for standalone / Streamlit Cloud deployment."""
    _sync_secrets_to_env()
    import main as verifact_main
    return verifact_main


def badge_class(verdict: str) -> str:
    return {
        "ENTAILED": "badge-entailed",
        "CONTRADICTED": "badge-contradicted",
        "UNSUPPORTED": "badge-unsupported",
    }.get(verdict, "badge-type")


# ---------------------------------------------------------
# Sidebar: Backend Status, Settings & Presets
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Engine Configuration")
    api_url = st.text_input("FastAPI Backend URL (optional)", value="http://127.0.0.1:8000")
    health = fetch_health(api_url)
    standalone_engine = None

    if health:
        st.success(f"FastAPI Backend Online ({health.get('nli_backend', 'unknown').upper()})")
        st.caption(
            f"**NLI Model:** `{health.get('model', 'N/A')}`  \n"
            f"**Vector Store:** `{health.get('vector_store', 'Qdrant')}`  \n"
            f"**Embeddings:** `{health.get('embedding_model', 'MiniLM')}`"
        )
    else:
        standalone_engine = load_standalone_engine()
        info = standalone_engine.root()
        st.success(f"Standalone Engine Online ({info.get('nli_backend', 'groq').upper()})")
        st.caption(
            f"**NLI Model:** `{info.get('model', 'N/A')}`  \n"
            f"**Vector Store:** `{info.get('vector_store', 'Qdrant')}`  \n"
            f"**Embeddings:** `{info.get('embedding_model', 'MiniLM')}`"
        )
        if not standalone_engine.groq_client:
            user_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
            if user_key:
                from groq import Groq
                os.environ["GROQ_API_KEY"] = user_key
                standalone_engine.groq_client = Groq(api_key=user_key)
                st.success("Groq API key applied!")
            else:
                st.warning("Add `GROQ_API_KEY` in Streamlit Secrets or enter it above.")

    st.divider()
    top_k = st.slider("Qdrant Top-k Premise Chunks", min_value=1, max_value=5, value=2)

    st.divider()
    st.markdown("### 📋 Clinical Demo Presets")
    selected_preset = st.selectbox("Load a sample case", list(PRESETS.keys()))
    if st.button("Load Selected Preset", use_container_width=True):
        p = PRESETS[selected_preset]
        st.session_state["note_id"] = p["note_id"]
        st.session_state["source_note"] = p["source_note"]
        st.session_state["discharge_summary"] = p["discharge_summary"]
        st.session_state.pop("last_result", None)


# Initialize defaults on first load
if "source_note" not in st.session_state:
    first = PRESETS["CABG Post-Op (Dosage & Disposition Errors)"]
    st.session_state["note_id"] = first["note_id"]
    st.session_state["source_note"] = first["source_note"]
    st.session_state["discharge_summary"] = first["discharge_summary"]


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">🩺 VeriFact — Clinical Discharge Summary Factuality Verifier</div>
        <div class="hero-sub">
            Two-stage hybrid audit engine: Qdrant dense evidence retrieval + Synthea-trained DeBERTa NLI + Deterministic clinical rule arbitration
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Input Workspace
# ---------------------------------------------------------
col1, col2 = st.columns(2, gap="large")
with col1:
    st.markdown("#### 📄 Source EHR Progress Note (Ground Truth)")
    source_note = st.text_area(
        "Source EHR Progress Note",
        key="source_note",
        height=210,
        label_visibility="collapsed",
        placeholder="Paste raw clinical admission/progress notes here...",
    )

with col2:
    st.markdown("#### 📝 Draft Discharge Summary (To Verify)")
    discharge_summary = st.text_area(
        "Draft Discharge Summary",
        key="discharge_summary",
        height=210,
        label_visibility="collapsed",
        placeholder="Paste AI-generated or draft discharge summary here...",
    )

ctrl1, ctrl2, _ = st.columns([2, 2, 4])
with ctrl1:
    note_id = st.text_input("Encounter / Note ID", key="note_id")
with ctrl2:
    st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
    run_btn = st.button("🔍 Run Factuality Audit", type="primary", use_container_width=True)

if run_btn:
    if not source_note.strip() or not discharge_summary.strip():
        st.warning("Please enter both a source EHR note and a draft discharge summary.")
    else:
        with st.spinner("Decomposing claims, retrieving Qdrant evidence, and running NLI + deterministic rules..."):
            try:
                if health:
                    resp = httpx.post(
                        f"{api_url.rstrip('/')}/verify",
                        json={
                            "note_id": note_id or "active_note",
                            "source_note": source_note,
                            "discharge_summary": discharge_summary,
                            "top_k_premises": top_k,
                        },
                        timeout=60.0,
                    )
                    if resp.status_code == 200:
                        st.session_state["last_result"] = resp.json()
                    else:
                        st.error(f"API returned status {resp.status_code}: {resp.text}")
                else:
                    if not standalone_engine.groq_client:
                        st.error("GROQ_API_KEY is missing. Add it in Streamlit Secrets or the sidebar.")
                    else:
                        req = standalone_engine.VerifyRequest(
                            note_id=note_id or "active_note",
                            source_note=source_note,
                            discharge_summary=discharge_summary,
                            top_k_premises=top_k,
                        )
                        result = standalone_engine.verify_discharge_summary(req)
                        st.session_state["last_result"] = (
                            result.model_dump() if hasattr(result, "model_dump") else result.dict()
                        )
            except Exception as exc:
                st.error(f"Verification failed: {exc}")

# ---------------------------------------------------------
# Results Dashboard
# ---------------------------------------------------------
res = st.session_state.get("last_result")
if res:
    st.divider()
    st.markdown("### 📊 Clinical Audit Results")

    score = res["factuality_score"]
    score_color = "#10b981" if score >= 90 else "#f59e0b" if score >= 60 else "#ef4444"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    metrics = [
        (k1, "Factuality Score", f"{score:.1f}%", score_color),
        (k2, "Total Claims", str(res["total_claims"]), "#0f172a"),
        (k3, "Entailed", str(res["entailed_claims"]), "#059669"),
        (k4, "Contradicted", str(res["contradicted_claims"]), "#dc2626"),
        (k5, "Unsupported", str(res["unsupported_claims"]), "#d97706"),
        (k6, "Rule Overrides", str(res["overrides_count"]), "#6d28d9"),
    ]
    for col, label, val, color in metrics:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value" style="color: {color};">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.progress(min(1.0, max(0.0, score / 100.0)))

    # Filter controls & JSON export
    fcol, dcol = st.columns([4, 1])
    with fcol:
        verdict_filter = st.radio(
            "Filter claims",
            ["All", "CONTRADICTED", "UNSUPPORTED", "ENTAILED", "Rule Overrides Only"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with dcol:
        st.download_button(
            "⬇ Export JSON",
            data=json.dumps(res, indent=2),
            file_name=f"verifact_audit_{res['note_id']}.json",
            mime="application/json",
            use_container_width=True,
        )

    verdicts = res.get("verdicts", [])
    if verdict_filter == "Rule Overrides Only":
        filtered = [v for v in verdicts if v.get("override_applied")]
    elif verdict_filter != "All":
        filtered = [v for v in verdicts if v.get("final_verdict") == verdict_filter]
    else:
        filtered = verdicts

    if not filtered:
        st.info("No claims match the selected filter.")
    else:
        for v in filtered:
            claim = v["claim"]
            fv = v["final_verdict"]
            nv = v["nli_verdict"]
            rv = v.get("rule_verdict") or "None"
            override_badge = '<span class="badge badge-override">RULE OVERRIDE</span>' if v.get("override_applied") else ""
            val_pill = f" · Value: <code>{claim['value']}</code>" if claim.get("value") else ""

            st.markdown(
                f"""
                <div class="claim-card {fv}">
                    <div>
                        <span class="badge {badge_class(fv)}">{fv}</span>
                        <span class="badge badge-type">{claim['id'].upper()} · {claim['entity_type']}</span>
                        {override_badge}
                    </div>
                    <div class="claim-text">{claim['claim_text']}</div>
                    <div class="meta-line">
                        NLI Verdict: <b>{nv}</b> · Rule Verdict: <b>{rv}</b>{val_pill}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Inspect Evidence & Reasoning ({claim['id']})"):
                st.markdown("**Retrieved Qdrant Premise:**")
                st.info(v["retrieved_premise"] or "No premise retrieved.")
                st.markdown("**Model & Rule Reasoning:**")
                st.code(v["reasoning"], language="text")
