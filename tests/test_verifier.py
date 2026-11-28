import sys
from pathlib import Path

cur_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(cur_dir / "src"))

from ai_lawyer.guardrails.verifier import CitationVerifier

verifier = CitationVerifier()

test_legal_text = """
The respondent is liable under Section 35 of the Consumer Protection Act, 2019 for deficiency in service.
Furthermore, the withholding of security deposit violates Section 10 of the Model Tenancy Act, 2021.
This conduct also constitutes cheating under Section 318 BNS.
However, the client also cited Section 999 of the Consumer Protection Act, 2019 which is completely bogus.
"""

print("=== Running Citation Verification on Generated Draft ===")
report = verifier.verify_document(test_legal_text)

print(f"Total Citations Analyzed: {report['total_citations_analyzed']}")
print(f"Verified Count: {report['verified_count']}")
print(f"Hallucination Count: {report['hallucination_count']}")
print(f"Verification Accuracy: {report['verification_accuracy_percent']}%")
print(f"Passed Verification: {report['passed_verification']}\n")

print("--- VERIFIED STATUTES ---")
for v in report["verified_citations"]:
    print(f"✔ [{v['status']}] {v['section']} of {v['act']} -> {v['title']}")

print("\n--- DETECTED HALLUCINATIONS ---")
for h in report["hallucinated_citations"]:
    print(f"✖ [{h['status']}] {h['citation']} -> Reason: {h['reason']}")
