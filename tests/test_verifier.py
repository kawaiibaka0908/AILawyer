import sys
from pathlib import Path

cur_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(cur_dir / "src"))

from ai_lawyer.guardrails.verifier import CitationVerifier

def test_citation_verifier():
    verifier = CitationVerifier()

    test_legal_text = """
    The respondent is liable under Section 35 of the Consumer Protection Act, 2019 for deficiency in service.
    Furthermore, the withholding of security deposit violates Section 10 of the Model Tenancy Act, 2021.
    This conduct also constitutes cheating under Section 318 BNS.
    However, the client also cited Section 999 of the Consumer Protection Act, 2019 which is completely bogus.
    """

    report = verifier.verify_document(test_legal_text)

    assert report["total_citations_analyzed"] >= 4
    assert report["verified_count"] >= 3
    assert report["hallucination_count"] >= 1
    assert any("999" in h["citation"] for h in report["hallucinated_citations"])

if __name__ == "__main__":
    test_citation_verifier()
    print("✔ test_verifier passed!")
