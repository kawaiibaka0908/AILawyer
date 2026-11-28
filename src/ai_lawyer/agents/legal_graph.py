"""
LangGraph Multi-Agent Legal Workflow for AI Lawyer.
Coordinates Intake, Statutory RAG, Devil's Advocate Analysis, and Document Drafting.
"""

import json
import time
import logging
from typing import TypedDict, List, Dict, Any, Optional

from langgraph.graph import StateGraph, START, END

from ..embeddings.hybrid_retriever import HybridLegalRetriever
from ..guardrails.verifier import CitationVerifier
from .llm_client import GeminiLegalClient

logger = logging.getLogger(__name__)


# Default Core Indian Legal Knowledge Base (Statutory Chunks)
CORE_INDIAN_STATUTES = [
    # Consumer Protection Act, 2019
    {
        "chunk_id": "cpa_sec_2_7_consumer",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "2(7)",
        "section_title": "Definition of Consumer",
        "content": "Section 2(7): 'Consumer' means any person who buys any goods for a consideration which has been paid or promised, or hires or avails of any service for a consideration. Does not include a person who obtains goods for resale or commercial purpose."
    },
    {
        "chunk_id": "cpa_sec_2_11_deficiency",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "2(11)",
        "section_title": "Deficiency in Service",
        "content": "Section 2(11): 'Deficiency' means any fault, imperfection, shortcoming or inadequacy in the quality, nature and manner of performance which is required to be maintained by or under any law or under a contract. Includes acts of negligence or withholding relevant information."
    },
    {
        "chunk_id": "cpa_sec_2_47_unfair_trade",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "2(47)",
        "section_title": "Unfair Trade Practice and Refusal of Refund",
        "content": "Section 2(47): 'Unfair trade practice' includes falsely representing that goods are of a particular standard, refusal to issue a bill or cash memo, refusal to refund consideration paid within thirty days if goods or services are defective or deficient, and deceptive dark patterns in e-commerce."
    },
    {
        "chunk_id": "cpa_sec_35_complaint_limitation",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "35 & 69",
        "section_title": "Manner of Filing Complaint and 2-Year Limitation Period",
        "content": "Section 35 & Section 69: A complaint may be filed with the District Consumer Commission electronically through e-Daakhil or physically. Section 69 mandates that no complaint shall be admitted unless it is filed within two years from the date on which the cause of action has arisen."
    },
    {
        "chunk_id": "cpa_sec_85_product_liability",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "85",
        "section_title": "Product Liability of Service Providers",
        "content": "Section 85: A service provider shall be liable in a product liability action if the service provided was deficient or inadequate in quality, nature or manner, or if there was an act of omission or commission causing harm."
    },

    # Model Tenancy Act, 2021 & Tenancy Laws
    {
        "chunk_id": "mta_sec_10_security_deposit",
        "act_name": "Model Tenancy Act, 2021",
        "section_number": "10",
        "section_title": "Security Deposit Ceiling and Mandatory Refund",
        "content": "Section 10: Security deposit to be paid by the tenant shall not exceed two months' rent for residential premises and six months' rent for non-residential premises. The landlord must refund the security deposit to the tenant at the time of taking over vacant possession, after deducting legitimate arrears."
    },
    {
        "chunk_id": "mta_sec_20_unlawful_eviction",
        "act_name": "Model Tenancy Act, 2021",
        "section_number": "20 & 21",
        "section_title": "Protection Against Unlawful Eviction and Lockout",
        "content": "Section 20 & 21: No landlord shall withhold or cut off any essential supply or service (water, electricity, access) enjoyed by the tenant. The landlord cannot forcibly dispossess the tenant without an order of the Rent Court following due notice of eviction."
    },
    {
        "chunk_id": "mta_sec_13_notice_period",
        "act_name": "Model Tenancy Act, 2021",
        "section_number": "13",
        "section_title": "Notice Period for Vacation and Termination",
        "content": "Section 13: Tenancy agreement shall determine on the expiry of the period specified in the agreement. Either party may terminate by giving one month's prior written notice unless otherwise agreed in the signed tenancy agreement."
    },

    # Bharatiya Nyaya Sanhita, 2023 (BNS) & Criminal Breach
    {
        "chunk_id": "bns_sec_316_criminal_breach",
        "act_name": "Bharatiya Nyaya Sanhita, 2023",
        "section_number": "316",
        "section_title": "Criminal Breach of Trust",
        "content": "Section 316 BNS: Whoever being entrusted with property, dishonestly misappropriates or converts to his own use that property, or dishonestly uses or disposes of that property in violation of any direction of law or contract, commits criminal breach of trust. Punishable with imprisonment up to 5 years."
    },
    {
        "chunk_id": "bns_sec_318_cheating",
        "act_name": "Bharatiya Nyaya Sanhita, 2023",
        "section_number": "318",
        "section_title": "Cheating and Dishonestly Inducing Delivery of Property",
        "content": "Section 318 BNS: Whoever deceives any person, fraudulently or dishonestly induces the person so deceived to deliver any property, commits cheating. Punishable with imprisonment up to 3 years, and where valuable property or money is dishonestly induced, imprisonment may extend to 7 years with fine."
    },

    # Employment & Code on Wages
    {
        "chunk_id": "wages_sec_17_timely_payment",
        "act_name": "Code on Wages, 2019",
        "section_number": "17",
        "section_title": "Timely Payment of Wages and Full & Final Settlement",
        "content": "Section 17: Where an employee is removed, dismissed, retrenched, or resigns, wages due to him shall be paid within two working days of his removal, dismissal, or resignation. Unlawful withholding of earned wages or notice pay is actionable under the labor commission."
    }
]


class LegalAgentState(TypedDict):
    """Shared state across the multi-agent legal reasoning graph."""
    raw_user_query: str
    case_category: str
    extracted_facts: Dict[str, Any]
    retrieved_sections: List[Dict[str, Any]]
    legal_rights_summary: str
    devils_advocate_loopholes: List[Dict[str, str]]
    recommended_strategy: str
    drafted_legal_notice: str
    citation_verification: Dict[str, Any]
    trace: List[Dict[str, Any]]
    elapsed_seconds: float


class AILawyerGraph:
    """Stateful LangGraph Multi-Agent Architecture for Indian Legal Counseling."""

    def __init__(self, retriever: Optional[HybridLegalRetriever] = None):
        self.llm = GeminiLegalClient()
        self.verifier = CitationVerifier()
        self.retriever = retriever or self._build_default_retriever()
        self.graph = self._compile_graph()

    def _build_default_retriever(self) -> HybridLegalRetriever:
        ret = HybridLegalRetriever()
        ret.add_documents(CORE_INDIAN_STATUTES)
        return ret

    def _compile_graph(self):
        workflow = StateGraph(LegalAgentState)

        # 1. Register Nodes
        workflow.add_node("intake_agent", self._node_intake)
        workflow.add_node("research_rag_agent", self._node_research_rag)
        workflow.add_node("devils_advocate_agent", self._node_devils_advocate)
        workflow.add_node("drafting_agent", self._node_drafting)
        workflow.add_node("verifier_agent", self._node_verifier)

        # 2. Sequential & Evaluated Edges
        workflow.add_edge(START, "intake_agent")
        workflow.add_edge("intake_agent", "research_rag_agent")
        workflow.add_edge("research_rag_agent", "devils_advocate_agent")
        workflow.add_edge("devils_advocate_agent", "drafting_agent")
        workflow.add_edge("drafting_agent", "verifier_agent")
        workflow.add_edge("verifier_agent", END)

        return workflow.compile()

    # --- Node 1: Intake & Fact Extraction Agent ---
    def _node_intake(self, state: LegalAgentState) -> Dict[str, Any]:
        query = state["raw_user_query"]
        trace = list(state.get("trace", []))

        prompt = f"""You are a Senior Legal Intake Advocate in India.
Analyze this citizen's grievance and extract the key legal facts in clean JSON format.

User Grievance:
"{query}"

Respond with ONLY valid JSON with this exact schema:
{{
  "case_category": "consumer" | "tenancy" | "employment" | "criminal_fraud" | "general_civil",
  "opposing_party": "Name or entity (e.g. Landlord, Flipkart, Employer, Builder)",
  "disputed_amount": "Amount in INR or 'Unspecified'",
  "incident_date_or_timeline": "Timeline or 'Unspecified'",
  "has_written_contract": true | false | "Unknown",
  "has_payment_proof": true | false | "Unknown",
  "core_grievance": "One sentence summary of the wrong done"
}}"""

        res_text = self.llm.generate(prompt)
        facts = {}
        category = "general_civil"

        try:
            # Clean JSON markdown fences
            clean = res_text.replace("```json", "").replace("```", "").strip()
            facts = json.loads(clean)
            category = facts.get("case_category", "general_civil")
        except Exception:
            facts = {
                "case_category": "consumer" if "refund" in query.lower() or "defective" in query.lower() else "tenancy",
                "opposing_party": "Opposing Party",
                "disputed_amount": "As stated in grievance",
                "core_grievance": query[:120]
            }
            category = facts["case_category"]

        trace.append({
            "step": 1,
            "agent": "Case Intake & Fact Extractor",
            "action": "Structured Fact Extraction",
            "detail": f"Category: {category.upper()} | Opposing Party: {facts.get('opposing_party')} | Disputed Sum: {facts.get('disputed_amount')}"
        })

        return {
            "case_category": category,
            "extracted_facts": facts,
            "trace": trace
        }

    # --- Node 2: Legal Research & Statutory RAG Agent ---
    def _node_research_rag(self, state: LegalAgentState) -> Dict[str, Any]:
        query = state["raw_user_query"]
        category = state.get("case_category", "general_civil")
        trace = list(state.get("trace", []))

        # Query Hybrid Retriever
        retrieval_query = f"{category} {query}"
        matched_chunks = self.retriever.retrieve(retrieval_query, top_k=3)

        # Generate Legal Assessment & Statutory Grounding
        sections_str = "\n\n".join([f"[{c['act_name']} - Section {c['section_number']}: {c['section_title']}]\n{c['content']}" for c in matched_chunks])

        prompt = f"""You are an Indian Legal Research Expert.
Analyze the user's grievance against the retrieved statutory provisions.

User Grievance:
"{query}"

Retrieved Statutory Provisions:
{sections_str}

Provide a crisp legal rights analysis covering:
1. Legal Cause of Action under Indian Law.
2. Exact Sections violated by the opposing party.
3. Remedies available (Refund, Compensation for Mental Agony, Litigation Costs, Criminal Breach).
4. Statutory Limitation Period (e.g. 2 years under CPA 2019)."""

        assessment = self.llm.generate(prompt)

        trace.append({
            "step": 2,
            "agent": "Statutory RAG Agent",
            "action": "Hybrid Retrieval & Rights Mapping",
            "detail": f"Retrieved {len(matched_chunks)} statutory provisions: {[c['section_title'] for c in matched_chunks]}"
        })

        return {
            "retrieved_sections": matched_chunks,
            "legal_rights_summary": assessment,
            "trace": trace
        }

    # --- Node 3: Devil's Advocate & Risk Evaluator Agent ---
    def _node_devils_advocate(self, state: LegalAgentState) -> Dict[str, Any]:
        query = state["raw_user_query"]
        facts = state.get("extracted_facts", {})
        sections = state.get("retrieved_sections", [])
        trace = list(state.get("trace", []))

        prompt = f"""You are a cynical, hard-hitting Senior Defense Counsel (Devil's Advocate) in Indian Courts.
Your job is to identify every WEAKNESS, LOOPHOLE, DEFENSE ARGUMENT, and PRACTICAL TRAP in the user's case so they are not blindsided.

User's Grievance:
"{query}"

Facts:
{json.dumps(facts, indent=2)}

Analyze and return 3-4 specific vulnerabilities in this exact structure:
1. Procedural/Limitation Trap (Is there a 2-year bar? Missing written agreement? Inadmissible WhatsApp messages?)
2. Counter-Allegation Risk (What will the opposing party claim in their reply? e.g. normal wear & tear, buyer negligence, user cancellation?)
3. Burden of Proof & Evidence Void (What critical receipt, bank statement, or inspection report is currently missing?)
4. Recommended Pre-Litigation Countermeasure (Action to fix the loophole before issuing notice)."""

        devil_analysis = self.llm.generate(prompt)

        trace.append({
            "step": 3,
            "agent": "Devil's Advocate & Risk Evaluator",
            "action": "Vulnerability & Counterargument Audit",
            "detail": "Audited case for limitation bars, evidentiary voids, and opposing defense claims."
        })

        return {
            "devils_advocate_loopholes": [{"analysis": devil_analysis}],
            "trace": trace
        }

    # --- Node 4: Formal Legal Notice & Complaint Drafting Agent ---
    def _node_drafting(self, state: LegalAgentState) -> Dict[str, Any]:
        facts = state.get("extracted_facts", {})
        assessment = state.get("legal_rights_summary", "")
        sections = state.get("retrieved_sections", [])
        trace = list(state.get("trace", []))

        sec_citations = ", ".join([f"{c['act_name']} Section {c['section_number']}" for c in sections])

        prompt = f"""You are an Advocate practicing before Indian Courts and Consumer Forums.
Draft a formal, legally enforceable LEGAL NOTICE that the user can print and send via Registered Post / Email.

Facts Extracted:
{json.dumps(facts, indent=2)}

Statutory Provisions to Cite:
{sec_citations}

The Legal Notice MUST follow formal Indian legal drafting conventions:
1. Header: 'LEGAL NOTICE (WITHOUT PREJUDICE)'
2. Addressed To: [Opposing Party Name / Designation]
3. 'Under instructions from my client / On behalf of...'
4. Numbered paragraphs reciting factual narrative in chronological sequence.
5. Exact Statutory Violations (citing the sections above).
6. Peremptory Demand: Directing the addressee to refund/comply with interest (18% p.a.) within 15 DAYS of receipt.
7. Final Warning: Incurring civil suit, consumer complaint, and criminal proceedings under BNS with full costs on default.
8. Sign-off block with date and place."""

        draft = self.llm.generate(prompt)

        trace.append({
            "step": 4,
            "agent": "Legal Notice & Complaint Drafter",
            "action": "Formal Document Generation",
            "detail": f"Drafted ready-to-serve Legal Notice citing {sec_citations} with 15-day peremptory demand."
        })

        return {
            "drafted_legal_notice": draft,
            "trace": trace
        }

    # --- Node 5: Anti-Hallucination Citation Verifier ---
    def _node_verifier(self, state: LegalAgentState) -> Dict[str, Any]:
        draft = state.get("drafted_legal_notice", "")
        rights = state.get("legal_rights_summary", "")
        trace = list(state.get("trace", []))

        # Run verification across both the legal rights analysis and the drafted notice
        combined_text = f"{rights}\n\n{draft}"
        verification_report = self.verifier.verify_document(combined_text)

        trace.append({
            "step": 5,
            "agent": "Anti-Hallucination Citation Verifier",
            "action": "Statutory Registry Cross-Verification",
            "detail": f"Verified {verification_report['verified_count']} valid statutes; Detected {verification_report['hallucination_count']} hallucinations. Accuracy: {verification_report['verification_accuracy_percent']}%."
        })

        return {
            "citation_verification": verification_report,
            "trace": trace
        }

    def consult(self, grievance: str) -> Dict[str, Any]:
        """Runs the legal multi-agent pipeline on a citizen's grievance."""
        start_t = time.time()
        initial_state: LegalAgentState = {
            "raw_user_query": grievance,
            "case_category": "general_civil",
            "extracted_facts": {},
            "retrieved_sections": [],
            "legal_rights_summary": "",
            "devils_advocate_loopholes": [],
            "recommended_strategy": "",
            "drafted_legal_notice": "",
            "citation_verification": {},
            "trace": [],
            "elapsed_seconds": 0.0
        }

        final_state = self.graph.invoke(initial_state)
        final_state["elapsed_seconds"] = round(time.time() - start_t, 2)
        return final_state
