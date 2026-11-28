import sys
from pathlib import Path

cur_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(cur_dir / "src"))

from ai_lawyer.ingestion.chunker import LegalSectionChunker

sample_law = """
CHAPTER IV
CONSUMER DISPUTES REDRESSAL COMMISSION

35. Manner in which complaint shall be made.— (1) A complaint, in relation to any goods sold or delivered or agreed to be sold or delivered or any service provided or agreed to be provided, may be filed with a District Commission by the consumer or any recognized consumer association.
Provided that where the consumer is a minor, the complaint may be filed by his guardian or parents.
Provided further that no such complaint shall be entertained unless it is filed within two years from the date on which the cause of action has arisen.

36. Proceedings before District Commission.— (1) Every proceeding before the District Commission shall be conducted by the President of that Commission and at least one member thereof sitting together.
Provided that where a member, for any reason, is unable to conduct a proceeding till it is completed, the President and the other member shall conduct such proceeding de novo.
"""

def test_legal_section_chunker():
    chunker = LegalSectionChunker(domain="consumer", act_name="Consumer Protection Act, 2019")
    chunks = chunker.extract_sections(sample_law)

    assert len(chunks) == 2, f"Expected 2 chunks, got {len(chunks)}"
    assert chunks[0]["section_number"] == "35"
    assert chunks[0]["has_proviso"] is True
    assert chunks[0]["has_limitation"] is True
    assert chunks[1]["section_number"] == "36"

if __name__ == "__main__":
    test_legal_section_chunker()
    print("✔ test_chunker passed!")
