import sys
from pathlib import Path

cur_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(cur_dir / "src"))

from ai_lawyer.embeddings.hybrid_retriever import HybridLegalRetriever

# Sample test statutory dataset
docs = [
    {
        "chunk_id": "cpa_sec_2_definitions",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "2",
        "section_title": "Definitions of Consumer and Deficiency",
        "content": "Section 2(7): Consumer means any person who buys any goods or hires any service for a consideration. Section 2(11): Deficiency means any fault, imperfection, shortcoming or inadequacy in the quality, nature and manner of performance."
    },
    {
        "chunk_id": "cpa_sec_35_complaint_procedure",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "35",
        "section_title": "Manner in which complaint shall be made",
        "content": "Section 35: A complaint in relation to any goods sold or service provided may be filed with a District Commission. Provided that no complaint shall be entertained unless filed within two years from the cause of action."
    },
    {
        "chunk_id": "cpa_sec_85_product_liability",
        "act_name": "Consumer Protection Act, 2019",
        "section_number": "85",
        "section_title": "Liability of Product Service Provider",
        "content": "Section 85: A product service provider shall be liable in a product liability action if the service provided was deficient or inadequate in quality, or did not conform to express warranty."
    },
    {
        "chunk_id": "tenancy_sec_10_security_deposit",
        "act_name": "Model Tenancy Act, 2021",
        "section_number": "10",
        "section_title": "Security Deposit Rules",
        "content": "Section 10: The security deposit to be paid by the tenant shall not exceed two months rent for residential premises. The landlord shall refund the security deposit to the tenant at the time of taking over vacant possession."
    }
]

retriever = HybridLegalRetriever()
retriever.add_documents(docs)

print("=== Test 1: Exact Statutory Query ===")
q1 = "Section 35 limitation period"
res1 = retriever.retrieve(q1, top_k=2)
for r in res1:
    print(f"[{r['chunk_id']}] (RRF Score: {r['rrf_score']}) -> {r['section_title']}")

print("\n=== Test 2: Layperson Conceptual Query ===")
q2 = "landlord took 50000 deposit and refusing to return it after I vacated"
res2 = retriever.retrieve(q2, top_k=2)
for r in res2:
    print(f"[{r['chunk_id']}] (RRF Score: {r['rrf_score']}) -> {r['section_title']}")
