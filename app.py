"""
AI Lawyer: Autonomous Indian Legal Advisory & Drafting System.
Built with LangGraph, Hybrid BM25-Vector RAG, Devil's Advocate Adversarial Auditing, and Anti-Hallucination Verification.
"""

import os
import sys
import json
import time
from pathlib import Path

# Ensure 'src' is in python path
current_dir = Path(__file__).resolve().parent
src_dir = current_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import streamlit as st
from ai_lawyer.agents.legal_graph import AILawyerGraph

# Page configuration
st.set_page_config(
    page_title="AI Lawyer - Indian Legal Advisory & Drafting",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for polished legal tech UI
st.markdown("""
<style>
    .reportview-container {
        background: #0d1117;
    }
    .main-header {
        font-family: 'Georgia', serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .dark .main-header {
        color: #F8FAFC;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .legal-card {
        background: #FFFFFF;
        border-radius: 10px;
        padding: 18px 22px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        margin-bottom: 16px;
    }
    .dark .legal-card {
        background: #1E293B;
        border-color: #334155;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-primary { background-color: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .badge-danger { background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
    .badge-success { background-color: #F0FDF4; color: #15803D; border: 1px solid #BBF7D0; }
    .badge-warning { background-color: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
    .notice-box {
        font-family: 'Courier New', Courier, monospace;
        background-color: #F8FAFC;
        border-left: 4px solid #0F172A;
        padding: 20px;
        border-radius: 4px;
        line-height: 1.6;
        white-space: pre-wrap;
    }
    .dark .notice-box {
        background-color: #0F172A;
        border-left: 4px solid #38BDF8;
        color: #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Initializing AI Lawyer Graph & Legal Statutes Registry...")
def get_ai_lawyer_graph():
    """Initializes and caches the multi-agent graph with the hybrid retriever."""
    return AILawyerGraph()


# Initialize Graph
lawyer_graph = get_ai_lawyer_graph()

# Session State for User Inputs
if "user_grievance" not in st.session_state:
    st.session_state.user_grievance = ""
if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None

# Pre-configured Citizen Grievance Scenarios
SCENARIOS = {
    "🏠 Tenancy Deposit Theft (Bangalore)": (
        "I vacated my 2BHK flat in Indiranagar, Bangalore on October 15, 2024 after serving 1 month notice "
        "as per our rent agreement. My landlord Rajesh Sharma took Rs 85,000 as security deposit. Now he is refusing "
        "to return the deposit, falsely claiming full repaint and deep cleaning costs of Rs 90,000 without sharing any "
        "receipts or contractor bills. He has stopped answering my phone calls and blocked me on WhatsApp."
    ),
    "📦 E-Commerce Defective Product & Refund Refusal": (
        "I bought an Asus gaming laptop worth Rs 68,000 on Flipkart on November 2, 2024. The package arrived with a "
        "cracked screen and damaged motherboard. I reported it within 2 hours of unboxing with photos and video unboxing proof. "
        "Flipkart customer support rejected my return request stating 'laptop falls under non-returnable brand policy' "
        "and told me to visit Asus service center. Asus refused claiming transit damage by seller. Neither party is refunding."
    ),
    "💼 Unlawful Termination & Unpaid Wages": (
        "I worked as a Senior Frontend Developer at a tech startup in Gurgaon for 14 months. On November 1st, the CEO "
        "abruptly fired me over a 5-minute Google Meet call without any prior written notice or performance improvement plan. "
        "My employment contract stipulates a mandatory 2-month notice period or severance pay. They have also withheld my "
        "salary for October (Rs 1,10,000) and refused to release my relieving letter and EPF settlement."
    ),
    "🏢 Builder Possession Delay (RERA Violation)": (
        "I booked a flat in Green Meadows project in Noida in 2020 with promised possession by December 2022. I have paid "
        "90% of the total flat cost (Rs 54 Lakhs) via bank loan. The construction is still incomplete after 2 years past the "
        "promised date. The builder is refusing to pay mandatory delay interest and threatening to cancel allotment if I "
        "escalate to the Real Estate Regulatory Authority (RERA)."
    )
}

# --- Sidebar: System Controls & Scenarios ---
with st.sidebar:
    st.markdown("### ⚖️ AI Lawyer Architecture")
    st.markdown("""
    **5-Node Stateful LangGraph:**
    1. 📝 **Intake Agent:** Extracts parties, amounts, and dates into schema.
    2. 🔍 **Hybrid RAG:** BM25 + Vector Retrieval over Indian statutes.
    3. 😈 **Devil's Advocate:** Adversarial audit for loopholes & defense traps.
    4. 📜 **Notice Drafter:** Formal 15-day peremptory legal notice.
    5. 🛡️ **Citation Verifier:** Validates section citations against statutory registry.
    """)

    st.markdown("---")
    st.markdown("### 📚 Real-World Indian Scenarios")
    st.caption("Click a scenario to automatically populate the grievance field:")
    
    for title, scenario_text in SCENARIOS.items():
        if st.button(title, use_container_width=True):
            st.session_state.user_grievance = scenario_text
            st.rerun()

    st.markdown("---")
    st.markdown("### 🏛️ Statutory Scope Covered")
    st.markdown("""
    - **Consumer Protection Act, 2019** (CPA)
    - **Model Tenancy Act, 2021** (MTA)
    - **Bharatiya Nyaya Sanhita, 2023** (BNS)
    - **Code on Wages, 2019**
    - **RERA Act, 2016**
    """)
    
    st.caption("Zero-cost Google Gemini API fallback chain active.")


# --- Main Dashboard ---
st.markdown('<div class="main-header">⚖️ AI Lawyer: Autonomous Legal Advisory & Notice Drafter</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Democratic access to actionable legal recourse in India with adversarial scrutiny and zero-hallucination statutory verification.</div>', unsafe_allow_html=True)

# User Grievance Input Form
with st.container():
    grievance_input = st.text_area(
        label="Describe your legal grievance or dispute in plain English / Hinglish:",
        value=st.session_state.user_grievance,
        height=140,
        placeholder="Example: My landlord in Bangalore is refusing to return my security deposit of Rs 60,000 after I vacated...",
        help="Detail the incident, amounts involved, opposing party, and timeline for optimal statutory matching."
    )

    col_btn, col_clear, _ = st.columns([2, 1, 4])
    with col_btn:
        submit_btn = st.button("⚖️ Initiate Legal Counsel & Drafting", type="primary", use_container_width=True)
    with col_clear:
        if st.button("🔄 Clear", use_container_width=True):
            st.session_state.user_grievance = ""
            st.session_state.analysis_result = None
            st.rerun()

# Processing Pipeline
if submit_btn:
    if not grievance_input.strip():
        st.warning("⚠️ Please enter your legal grievance or select a sample scenario from the sidebar.")
    else:
        with st.status("🧑‍⚖️ Orchestrating Multi-Agent Legal Pipeline...", expanded=True) as status:
            st.write("1️⃣ **Intake Agent:** Analyzing narrative and extracting structured legal facts...")
            time.sleep(0.3)
            st.write("2️⃣ **Hybrid RAG Agent:** Performing BM25 + Vector retrieval over statutory databases...")
            time.sleep(0.3)
            st.write("3️⃣ **Devil's Advocate:** Stress-testing case vulnerabilities, limitation periods, and opposing defenses...")
            time.sleep(0.3)
            st.write("4️⃣ **Document Drafter:** Generating formal 'Without Prejudice' Legal Notice...")
            time.sleep(0.3)
            st.write("5️⃣ **Anti-Hallucination Verifier:** Cross-referencing section citations with Indian Statute Registry...")
            
            try:
                result = lawyer_graph.consult(grievance_input)
                st.session_state.analysis_result = result
                status.update(label=f"✅ Legal Consultation Complete in {result.get('elapsed_seconds', 0)}s!", state="complete", expanded=False)
            except Exception as e:
                status.update(label=f"❌ Error during legal pipeline: {str(e)}", state="error")
                st.error(f"Execution Error: {str(e)}")

# Display Results
res = st.session_state.analysis_result
if res:
    st.markdown("---")
    
    # Key Summary Metrics Bar
    facts = res.get("extracted_facts", {})
    verification = res.get("citation_verification", {})
    accuracy = verification.get("verification_accuracy_percent", 100)
    
    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.metric(label="Case Category", value=res.get("case_category", "Civil").upper())
    with m_col2:
        st.metric(label="Disputed Amount", value=str(facts.get("disputed_amount", "Unspecified")))
    with m_col3:
        st.metric(label="Opposing Party", value=str(facts.get("opposing_party", "Opponent"))[:18])
    with m_col4:
        st.metric(label="Citation Accuracy", value=f"{accuracy}%", delta="Verified" if accuracy == 100 else "Flagged")
    with m_col5:
        st.metric(label="Execution Time", value=f"{res.get('elapsed_seconds', 0)}s")

    # Agent Trace Expander
    with st.expander("🔍 View Multi-Agent Execution Trace & Timeline", expanded=False):
        for step in res.get("trace", []):
            st.markdown(f"**Step {step.get('step')}: {step.get('agent')}** — *{step.get('action')}*")
            st.caption(f"Details: {step.get('detail')}")

    # 4 Output Tabs
    tab_facts, tab_devil, tab_notice, tab_verifier = st.tabs([
        "📋 Case Fact Sheet & Law",
        "😈 Devil's Advocate Audit",
        "📜 Formal Legal Notice",
        "🛡️ Citation Verification Report"
    ])

    # --- TAB 1: Fact Sheet & Statutory Law ---
    with tab_facts:
        col_f1, col_f2 = st.columns([1, 1])
        
        with col_f1:
            st.markdown("#### 📝 Extracted Case Facts")
            st.json(facts)

        with col_f2:
            st.markdown("#### ⚖️ Legal Rights & Statutory Grounding")
            st.markdown(res.get("legal_rights_summary", "No legal rights summary available."))

        st.markdown("#### 📚 Retrieved Statutory Sections (Hybrid BM25 + Vector)")
        for sec in res.get("retrieved_sections", []):
            with st.expander(f"📌 {sec.get('act_name')} — Section {sec.get('section_number')}: {sec.get('section_title')}"):
                st.write(sec.get("content"))
                if sec.get("has_limitation"):
                    st.caption("⏳ **Limitation Period Specified** in this section.")
                if sec.get("has_penalty"):
                    st.caption("🚨 **Penal/Criminal Sanction** associated with this section.")

    # --- TAB 2: Devil's Advocate Adversarial Audit ---
    with tab_devil:
        st.markdown("### 😈 Devil's Advocate Vulnerability & Risk Assessment")
        st.info("⚠️ This adversarial audit simulates how the opposing party's senior advocate will attack your case. Review these gaps to bulletproof your position before issuing notice.")

        loopholes = res.get("devils_advocate_loopholes", [])
        if loopholes:
            for item in loopholes:
                st.markdown(item.get("analysis", ""))
        else:
            st.write("No vulnerability assessment generated.")

    # --- TAB 3: Formal Legal Notice Draft ---
    with tab_notice:
        st.markdown("### 📜 Legally Enforceable Demand Notice")
        st.caption("Formal notice drafted under Indian civil drafting rules with 15-day peremptory demand and 18% p.a. interest clause.")

        notice_text = res.get("drafted_legal_notice", "")
        
        # Action Buttons for Notice
        col_c1, col_c2, _ = st.columns([1.5, 1.5, 4])
        with col_c1:
            st.download_button(
                label="📥 Download Notice (.txt)",
                data=notice_text,
                file_name=f"legal_notice_{facts.get('case_category', 'dispute')}.txt",
                mime="text/plain",
                use_container_width=True
            )
        with col_c2:
            st.download_button(
                label="📄 Download Notice (.md)",
                data=notice_text,
                file_name=f"legal_notice_{facts.get('case_category', 'dispute')}.md",
                mime="text/markdown",
                use_container_width=True
            )

        st.markdown(f'<div class="notice-box">{notice_text}</div>', unsafe_allow_html=True)

    # --- TAB 4: Statutory Citation Verification ---
    with tab_verifier:
        st.markdown("### 🛡️ Anti-Hallucination Statutory Audit")
        st.caption("Guarantees that every section and Act cited in the drafted notice actually exists in authentic Indian law.")

        v_col1, v_col2, v_col3 = st.columns(3)
        with v_col1:
            st.metric("Statutes Verified", verification.get("verified_count", 0))
        with v_col2:
            st.metric("Hallucinations Detected", verification.get("hallucination_count", 0))
        with v_col3:
            st.metric("Registry Accuracy", f"{verification.get('verification_accuracy_percent', 100)}%")

        verified_list = verification.get("verified_citations", [])
        hallucinated_list = verification.get("hallucinated_citations", [])
        unrecognized_list = verification.get("unrecognized_acts", [])

        if verified_list or hallucinated_list or unrecognized_list:
            st.markdown("#### 🔎 Citation Audit Table")
            for c in verified_list:
                with st.container():
                    st.markdown(f"**✅ Section {c.get('section')} of {c.get('act')}** — `VERIFIED IN STATUTE`")
                    st.caption(f"Matched Authority: *{c.get('title')}* (Mention: `{c.get('citation')}`)")
                    st.divider()
            for h in hallucinated_list:
                with st.container():
                    st.markdown(f"**❌ Section {h.get('section')} of {h.get('act')}** — `HALLUCINATED / INVALID`")
                    st.caption(f"Reason: *{h.get('reason')}* (Mention: `{h.get('citation')}`)")
                    st.divider()
            for u in unrecognized_list:
                with st.container():
                    st.markdown(f"**⚠️ {u.get('citation')}** — `UNRECOGNIZED STATUTE`")
                    st.caption(f"Note: *{u.get('reason')}*")
                    st.divider()
        else:
            st.info("No specific statutory citations were extracted from the document.")

# Footer
st.markdown("---")
st.caption("⚖️ **AI Lawyer** | Built for Educational & Civic Empowerment Purposes. Not a substitute for formal representation by an enrolled advocate of the Bar Council of India.")
