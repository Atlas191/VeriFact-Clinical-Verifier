# VeriFact: Clinical Discharge Summary Factuality Verifier

An automated clinical audit engine designed to detect, refute, and explain hallucinations in AI-generated hospital discharge summaries and care plans.

VeriFact combines **dense semantic vector retrieval (Qdrant + MiniLM)**, **Natural Language Inference (Synthea-trained DeBERTa-v3 or Groq LLM fallback)**, and a **deterministic clinical rule engine** with **priority arbitration** to catch safety-critical errors in dosages, frequencies, discontinued medications, and discharge dispositions.

---

## 1. Problem Statement & Clinical Motivation

Large Language Models (LLMs) used to draft hospital discharge summaries from raw Electronic Health Record (EHR) progress notes frequently introduce subtle, high-risk hallucinations:
- **Near-Miss Dosage Alterations:** Modifying a dose slightly (e.g., Aspirin `81mg` $\rightarrow$ `80mg`, Prednisone `40mg` $\rightarrow$ `45mg`).
- **Multi-Drug Cross-Talk:** Binding one medication's dosage or frequency to another drug in the same sentence.
- **Schedule Discrepancies:** Shifting administration frequency (e.g., `BID` $\rightarrow$ `daily` or `TID`).
- **Temporal Incoherence:** Listing a medication at discharge even though it was discontinued earlier during admission.
- **Disposition Contradictions:** Stating a patient was discharged `home` when the EHR confirms transfer to a `skilled nursing facility (SNF)`.

Zero-shot LLMs often "soft-entail" these near-miss discrepancies because the sentence remains clinically fluent. **VeriFact solves this with a dual-stream architecture where a deterministic rule layer strictly overrides soft AI entailments whenever hard clinical conflicts are detected.**

---

## 2. System Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Ingestion & Decomposition"]
        A[Draft Discharge Summary] --> B[Atomic Claim Decomposition<br/>Groq: openai/gpt-oss-120b]
        B --> C1[Medication & Dosage Claims]
        B --> C2[Frequency & Temporal Claims]
        B --> C3[Diagnosis & Disposition Claims]
    end

    subgraph S2["Stage 2: Premise Indexing & Targeted Retrieval"]
        D[Raw EHR Progress Note] --> E[ClinicalVectorIndexer<br/>Sliding Window 150w / 30w overlap]
        E --> F[Dense Embeddings<br/>sentence-transformers/all-MiniLM-L6-v2]
        F --> G[(In-Memory Qdrant Store)]
        C1 & C2 & C3 --> H[PremiseRetriever<br/>top_k=2 Evidence Chunks]
        G --> H
        H --> I[Targeted Evidence Premise]
    end

    subgraph S3["Stage 3: Dual-Stream Verification & Arbitration"]
        I --> J[Stream A: Semantic NLI<br/>Local DeBERTa-v3 zoRoo12/verifact-deberta-nli<br/>or Groq Fallback]
        I --> K[Stream B: Deterministic Rule Engine<br/>Spatial Dosage Binding + Frequency Regex + Disposition]

        J --> L{Priority Arbitration}
        K --> L

        L -->|Rule CONTRADICTED Overrides NLI| M[Final Verdict<br/>ENTAILED / CONTRADICTED / UNSUPPORTED]
        M --> N[Factuality Score & Streamlit Audit UI]
    end
```

---

## 3. Repository Structure

```text
VeriFactt/
├── app.py                              # Modern Streamlit Clinical Audit Dashboard
├── main.py                             # FastAPI backend & dual-backend verification pipeline
├── requirements.txt                    # Consolidated Python dependencies
├── verifact/
│   ├── indexer.py                      # Sliding-window chunker + Qdrant in-memory indexer
│   ├── retriever.py                    # Top-k premise retriever per atomic claim
│   ├── rules.py                        # Spatial proximity dosage, frequency & disposition rules
│   └── local_nli.py                    # Local DeBERTa-v3 NLI wrapper (HF Hub & local checkpoints)
├── train/
│   ├── make_synthea_data.py            # Synthea EHR CSV -> grounded NLI dataset generator
│   └── train_nli.py                    # FP32 PyTorch fine-tuning loop with NaN guard
├── notebooks/
│   └── train_nli_colab.ipynb           # 1-click Google Colab GPU training & HF Hub export
└── benchmarks/
    ├── benchmark_m3.py                 # 40-claim M3 benchmark & ablation (Groq baseline vs. Hybrid)
    ├── benchmark_m3_results.json       # Recorded M3 benchmark outputs
    ├── benchmark_m4.py                 # 40-claim M4 benchmark (Synthea DeBERTa vs. Hybrid)
    └── benchmark_m4_results.json       # Recorded M4 benchmark outputs
```

---

## 4. Milestone Progress Breakdown

### Milestone 1: Core API & Factuality Scoring
- Built FastAPI verification server ([`main.py`](file:///Users/nikhilkumar/Documents/VeriFactt/main.py)) with Pydantic schemas (`VerifyRequest`, `AtomicClaim`, `FinalClaimVerdict`, `VerifyResponse`).
- Integrated Groq structured JSON outputs and implemented composite factuality scoring ($\frac{\text{Entailed Claims}}{\text{Total Claims}} \times 100\%$).

### Milestone 2: Modular Indexing, Retrieval & Deterministic Rules
- **Vector Indexing ([`verifact/indexer.py`](file:///Users/nikhilkumar/Documents/VeriFactt/verifact/indexer.py)):** Sliding-window word chunking (`chunk_size=150`, `overlap=30`) + `sentence-transformers/all-MiniLM-L6-v2` embeddings in an in-memory Qdrant collection.
- **Targeted Retrieval ([`verifact/retriever.py`](file:///Users/nikhilkumar/Documents/VeriFactt/verifact/retriever.py)):** Pulls top-$k$ ($k=2$) evidence chunks per atomic claim to prevent context dilution.
- **Deterministic Rules ([`verifact/rules.py`](file:///Users/nikhilkumar/Documents/VeriFactt/verifact/rules.py)):** Character-proximity dosage binding ($\le 60$ chars), canonical frequency normalization (`QD`, `BID`, `TID`, `QID`, `QHS`, `PRN`), clinical stopword filtering, and disposition conflict detection.

### Milestone 3: Data Synchronization, Prompt Fixes & Ablation
- **40-Claim Benchmark ([`benchmarks/benchmark_m3.py`](file:///Users/nikhilkumar/Documents/VeriFactt/benchmarks/benchmark_m3.py)):** Curated 40 clinical claims across 5 specialties (Cardiology, Pulmonology, Infectious Disease, Endocrinology, Neurology).
- **LLM Upgrade & Prompt Fixes:** Migrated to `openai/gpt-oss-120b` (`max_tokens=800`), fixed multi-drug list truncation after colons, and enforced temporal context binding for discontinued medications.

### Milestone 4: Synthea-Trained Local NLI Model & Streamlit UI
- **Synthea EHR-to-NLI Pipeline ([`train/make_synthea_data.py`](file:///Users/nikhilkumar/Documents/VeriFactt/train/make_synthea_data.py)):** Converts MITRE's official Synthea EHR CSVs (`encounters`, `medications`, `conditions`, `observations`, `procedures`) into **12,083 training** and **2,819 validation** pairs with patient-level splitting and strict disjointness from the 40 benchmark drugs.
- **FP32 Fine-Tuning ([`train/train_nli.py`](file:///Users/nikhilkumar/Documents/VeriFactt/train/train_nli.py)):** Fine-tuned `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` on Google Colab T4 GPU in full `float32` (preventing 16-bit `NaN` divergence), achieving **99.93% validation accuracy** and **0.9993 macro-F1** on held-out Synthea patients.
- **Hugging Face Hub Hosting & Dual-Backend Dispatch:** Published the trained model at [`zoRoo12/verifact-deberta-nli`](https://huggingface.co/zoRoo12/verifact-deberta-nli) and wired `NLI_BACKEND=local|groq` with automatic fallback in [`main.py`](file:///Users/nikhilkumar/Documents/VeriFactt/main.py).
- **Modern Streamlit UI ([`app.py`](file:///Users/nikhilkumar/Documents/VeriFactt/app.py)):** Interactive clinical audit dashboard with live backend health status, one-click presets, KPI metrics, verdict filters, Qdrant evidence inspection, and JSON report export.

---

## 5. Quantitative Benchmark Results

### Milestone 3: Zero-Shot LLM (`openai/gpt-oss-120b`) vs. Hybrid VeriFact (40 Claims)

| Metric | Baseline (Groq NLI Only) | Hybrid (Groq + Rules) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 92.50% | **95.00%** (38/40) | **+2.50%** |
| **Macro-F1** | 90.18% | **93.06%** | **+2.88%** |
| **Weighted-F1** | 92.29% | **94.69%** | **+2.40%** |
| **Contradicted F1** | 93.62% | **95.83%** | **+2.22%** |
| **Unsupported F1** | 76.92% | **83.33%** | **+6.41%** |

### Milestone 4: Synthea-Trained DeBERTa (`zoRoo12/verifact-deberta-nli`) with Qdrant Retrieval Enabled (40 Unseen Claims)

| Configuration | Accuracy | Macro-F1 | `ENTAILED` F1 | `CONTRADICTED` F1 | `UNSUPPORTED` F1 | Correct |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trained DeBERTa (NLI Only)** | 77.5% | 76.3% | 82.4% | 82.9% | 63.6% | 31 / 40 |
| **Trained DeBERTa + Rules (Hybrid)** | **87.5%** | **84.5%** | **82.4%** | **93.3%** | **77.8%** | **35 / 40** |
| **Rule Layer Delta** | **+10.0%** | **+8.2%** | +0.0% | **+10.4%** | **+14.2%** | **+4 Claims** |

- **Zero Unsafe False Entailments:** Out of 30 `CONTRADICTED` and `UNSUPPORTED` claims, 0 were falsely predicted as `ENTAILED`.
- **100% Override Precision:** All 4 deterministic rule overrides (`Home` vs. `SNF`, `Atorvastatin 25mg` vs. `80mg`, and `Insulin Glargine` `40`/`22` vs. `4 units`) fixed model misses.

---

## 6. Quickstart: Running Locally

### 1. Setup Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `.env`
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
NLI_BACKEND=local
LOCAL_NLI_PATH=zoRoo12/verifact-deberta-nli
```
*(Set `NLI_BACKEND=groq` to run zero-shot cloud NLI without downloading DeBERTa weights. If local weights are unavailable, `main.py` automatically falls back to Groq.)*

### 3. Launch the Backend & Streamlit UI
**Terminal 1 — FastAPI Backend:**
```bash
source .venv/bin/activate
uvicorn main:app --reload --port 8000
```
*(Swagger API docs available at `http://127.0.0.1:8000/docs`)*

**Terminal 2 — Modern Streamlit Dashboard:**
```bash
source .venv/bin/activate
streamlit run app.py
```
*(Opens in browser at `http://localhost:8501`)*

---

## 7. Reproducing Training & Benchmarks

- **Colab GPU Training:** Open [`notebooks/train_nli_colab.ipynb`](file:///Users/nikhilkumar/Documents/VeriFactt/notebooks/train_nli_colab.ipynb) in Google Colab (T4 GPU) to download Synthea CSVs, generate `data/train.jsonl` & `data/val.jsonl`, and fine-tune DeBERTa-v3.
- **Local Data Generation & Training:**
  ```bash
  python train/make_synthea_data.py --synthea_dir data/synthea --out data
  python train/train_nli.py --model MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli --epochs 3 --batch_size 16 --max_len 256 --out models/verifact-nli
  ```
- **Run Benchmarks:**
  ```bash
  python benchmarks/benchmark_m3.py
  python benchmarks/benchmark_m4.py --model_dir zoRoo12/verifact-deberta-nli
  ```
