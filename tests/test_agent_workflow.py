import sys
from pathlib import Path

cur_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(cur_dir / "src"))

from ai_lawyer.agents.legal_graph import AILawyerGraph

lawyer = AILawyerGraph()

grievance = (
    "My landlord in Bangalore is refusing to return my security deposit of Rs 75,000 "
    "even though I vacated the flat on October 31st with 1 month notice as per agreement. "
    "He stopped picking up calls and now claims there is paint damage of 50000 which is fake."
)

print(f"=== Testing Legal Multi-Agent Graph on User Grievance ===\n{grievance}\n")
result = lawyer.consult(grievance)

print("="*60)
print(f"Workflow Completed in {result.get('elapsed_seconds')}s")
print(f"Case Category: {result.get('case_category')}")
print(f"Extracted Facts: {result.get('extracted_facts')}")
print("="*60)

print("\n--- AGENT 1 & 2: LEGAL RIGHTS & STATUTORY CITATIONS ---")
print(result.get("legal_rights_summary")[:400] + "...\n")

print("--- AGENT 3: DEVIL'S ADVOCATE (LOOPHOLES & RISKS) ---")
devil = result.get("devils_advocate_loopholes", [{}])[0].get("analysis", "")
print(devil[:400] + "...\n")

print("--- AGENT 4: READY-TO-SEND LEGAL NOTICE DRAFT ---")
draft = result.get("drafted_legal_notice", "")
print(draft[:500] + "...\n")
print("="*60)
