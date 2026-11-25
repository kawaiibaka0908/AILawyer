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

chunker = LegalSectionChunker(domain="consumer", act_name="Consumer Protection Act, 2019")
chunks = chunker.extract_sections(sample_law)

print(f"Extracted {len(chunks)} legal section chunks.\n")
for c in chunks:
    print(f"--- Chunk: {c['chunk_id']} ---")
    print(f"Title: {c['section_title']}")
    print(f"Has Proviso: {c['has_proviso']} | Has Limitation: {c['has_limitation']}")
    print(f"Content Preview:\n{c['content'][:180]}...\n")
