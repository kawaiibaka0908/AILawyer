# ⚖️ AI Lawyer: Autonomous Indian Legal Advisory & Notice Drafter

An autonomous multi-agent legal intelligence platform tailored for Indian civic and commercial disputes. Built with **LangGraph**, **Hybrid BM25 + Vector Retrieval**, **Adversarial "Devil's Advocate" Auditing**, and an **Anti-Hallucination Citation Verifier**.

---

## 🎯 The Problem: Why Naive RAG Fails in Indian Law

Traditional RAG setups (generic 500-character chunking + cosine similarity) catastrophically fail in legal advisory for four critical reasons:

1. **Splitting Provisos & Exceptions from Charging Sections:**
   In Indian statutes, a section's core rule is often negated or qualified by a *Proviso* or *Explanation* (e.g., Section 35 of the Consumer Protection Act includes a strict 2-year limitation period). Naive fixed-size chunking severs the proviso into an adjacent chunk, leading models to advise clients on barred claims.
2. **Dense Vector Search Fails on Alphanumeric Section Numbers:**
   Pure embeddings struggle with tokens like `"Section 35(1)(a)"` or `"BNS 318"`. Hybrid search combining exact BM25 keyword matching with dense semantics is mandatory.
3. **LLM Sycophancy & False Optimism:**
   Standard LLMs tell users what they want to hear ("*You have a 100% win rate!*"). Real advocates need an adversarial **Devil's Advocate** to expose procedural traps, missing receipts, and likely counter-defenses before filing.
4. **Dangerous Statutory Hallucinations:**
   LLMs routinely fabricate legal citations (e.g., citing non-existent sections or confusing repealed IPC sections with new BNS 2023 provisions). Strict guardrail verification against authentic statutory registers is essential.

---

## 🏗️ 5-Node LangGraph Architecture

```
                 [Citizen Grievance]
                          │
                          ▼
             ┌─────────────────────────┐
             │   1. Case Intake Agent   │  Extracts facts, opposing parties,
             │    (Fact Extraction)    │  timeline, and disputed amounts.
             └────────────┬────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │  2. Statutory RAG Agent │  Hybrid BM25 + Vector search with
             │  (Rights & Cause of Act)│  Reciprocal Rank Fusion (RRF).
             └────────────┬────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │ 3. Devil's Advocate     │  Adversarial audit exposing limitation
             │ (Adversarial Evaluator) │  traps, evidence gaps & counter-claims.
             └────────────┬────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │ 4. Document Drafter     │  Generates formal "Without Prejudice"
             │ (Notice & Claim Drafter)│  Legal Notice with 15-day demand.
             └────────────┬────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │ 5. Citation Verifier    │  Cross-references citations against
             │ (Anti-Hallucination)    │  authentic Indian statute registry.
             └────────────┬────────────┘
                          │
                          ▼
            [Verified Legal Advisory & Notice]
```

---

## 🏛️ Statutory Coverage

- **Consumer Protection Act, 2019 (CPA):** Deficiency in service, unfair trade practices, e-commerce dark patterns, 2-year limitation periods.
- **Model Tenancy Act, 2021 (MTA):** Security deposit ceilings, unlawful deductions, lockout protections.
- **Bharatiya Nyaya Sanhita, 2023 (BNS):** Criminal breach of trust (Sec. 316), Cheating & fraud (Sec. 318).
- **Code on Wages, 2019:** Mandatory full-and-final settlement within 2 working days, unlawful wage deductions.
- **Real Estate (Regulation and Development) Act, 2016 (RERA):** Possession delays and mandatory interest.

---

## 🚀 Quickstart & Setup

### 1. Prerequisites
- Python 3.10+
- Google Gemini API Key (`GEMINI_API_KEY`)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/kawaiibaka0908/AILawyer.git
cd AILawyer

# Install dependencies
pip install -r requirements.txt
```

### 3. Set Environment Variable
```bash
# Windows PowerShell
$env:GEMINI_API_KEY="your-google-gemini-api-key"

# Linux / macOS
export GEMINI_API_KEY="your-google-gemini-api-key"
```

### 4. Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## 🧪 Running Automated Tests

AI Lawyer includes modular unit and end-to-end integration tests:

```bash
# Run Section-Aware Chunker Test
python -m pytest tests/test_chunker.py -v

# Run Hybrid BM25 + Vector Retriever Test
python -m pytest tests/test_hybrid.py -v

# Run Anti-Hallucination Citation Verifier Test
python -m pytest tests/test_verifier.py -v

# Run Full 5-Node LangGraph Integration Test
python -m pytest tests/test_agent_workflow.py -v
```

---

## 📁 Repository Structure

```
AILawyer/
├── app.py                            # Streamlit Interactive Legal Dashboard
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation
├── src/
│   └── ai_lawyer/
│       ├── agents/
│       │   ├── legal_graph.py        # 5-Node LangGraph StateGraph orchestrator
│       │   └── llm_client.py         # Multi-model Gemini fallback chain
│       ├── embeddings/
│       │   └── hybrid_retriever.py   # PureBM25 + ChromaDB + Reciprocal Rank Fusion
│       ├── guardrails/
│       │   └── verifier.py           # Statutory Citation & Anti-Hallucination Verifier
│       ├── ingestion/
│       │   ├── chunker.py            # Section-aware legal chunker (with provisos)
│       │   └── fetcher.py            # Statutory PDF fetcher
│       └── drafting/                 # Templates for court complaints & notices
└── tests/
    ├── test_chunker.py               # Unit test for proviso preservation
    ├── test_hybrid.py                # Retrieval precision benchmarks
    ├── test_verifier.py              # Hallucination interception test
    └── test_agent_workflow.py        # End-to-end pipeline verification
```

---

## ⚖️ Legal Disclaimer

*AI Lawyer is built for educational, research, and civic awareness purposes. Outputs do not constitute formal attorney-client privilege or representation by an enrolled advocate of the Bar Council of India.*
