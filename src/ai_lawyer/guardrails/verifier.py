"""
Anti-Hallucination Citation Verifier for AI Lawyer.
Parses statutory citations from generated legal drafts and cross-references them
against verified legislative databases to prevent non-existent section hallucinations.
"""

import re
import logging
from typing import Dict, Any, List, Tuple, Optional

logger = logging.getLogger(__name__)


# Authoritative Registry of Valid Sections for Supported Indian Statutes
STATUTE_REGISTRY = {
    "consumer_protection_act": {
        "canonical_name": "Consumer Protection Act, 2019",
        "aliases": ["cpa", "consumer protection act", "consumer protection act, 2019", "copra"],
        "valid_sections": {
            "2": "Definitions",
            "2(7)": "Definition of Consumer",
            "2(10)": "Definition of Defect",
            "2(11)": "Deficiency in Service",
            "2(47)": "Unfair Trade Practice",
            "34": "Jurisdiction of District Commission",
            "35": "Manner in which complaint shall be made",
            "36": "Proceedings before District Commission",
            "38": "Procedure on admission of complaint",
            "39": "Findings of District Commission",
            "47": "Jurisdiction of State Commission",
            "58": "Jurisdiction of National Commission",
            "69": "Limitation Period (2 Years)",
            "84": "Product Liability of Manufacturer",
            "85": "Product Liability of Service Provider",
            "86": "Product Liability of Product Seller"
        }
    },
    "model_tenancy_act": {
        "canonical_name": "Model Tenancy Act, 2021",
        "aliases": ["mta", "model tenancy act", "model tenancy act, 2021", "tenancy act"],
        "valid_sections": {
            "4": "Mandatory Tenancy Agreement",
            "8": "Rent payable",
            "9": "Revision of rent",
            "10": "Security Deposit limits and refund",
            "13": "Notice period for vacation",
            "15": "Maintenance of property",
            "20": "Protection against withholding essential supply",
            "21": "Protection against unlawful eviction",
            "22": "Eviction and recovery of possession",
            "23": "Compensation for non-vacation"
        }
    },
    "bharatiya_nyaya_sanhita": {
        "canonical_name": "Bharatiya Nyaya Sanhita, 2023",
        "aliases": ["bns", "bharatiya nyaya sanhita", "bharatiya nyaya sanhita, 2023"],
        "valid_sections": {
            "316": "Criminal Breach of Trust",
            "317": "Criminal Breach of Trust by carrier",
            "318": "Cheating",
            "319": "Cheating by personation",
            "320": "Cheating and dishonestly inducing delivery of property",
            "336": "Forgery",
            "338": "Forgery of valuable security"
        }
    },
    "code_on_wages": {
        "canonical_name": "Code on Wages, 2019",
        "aliases": ["code on wages", "code on wages, 2019", "wages code"],
        "valid_sections": {
            "17": "Payment of wages and time limit",
            "18": "Deductions which may be made from wages",
            "19": "Deductions for absence from duty",
            "20": "Deductions for damage or loss"
        }
    }
}


class CitationVerifier:
    """Extracts and validates statutory citations to eliminate legal hallucinations."""

    def __init__(self, custom_registry: Dict[str, Any] = None):
        self.registry = custom_registry or STATUTE_REGISTRY

    def _normalize_act_name(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        t_lower = text.lower()
        for act_key, info in self.registry.items():
            for alias in info["aliases"]:
                if alias in t_lower:
                    return act_key, info["canonical_name"]
        return None, None

    def extract_citations(self, text: str) -> List[Dict[str, str]]:
        """Regex parses citations like 'Section 35 of the Consumer Protection Act' or 'Section 10, Model Tenancy Act'."""
        citations = []
        
        # Regex patterns covering Indian drafting styles
        patterns = [
            # "Section 35 of the Consumer Protection Act, 2019"
            r'Section\s+(\d+(?:\(\w+\))*)\s+(?:of\s+(?:the\s+)?)?([A-Za-z\s,]+(?:Act|Sanhita|Code)[A-Za-z0-9,\s]*)',
            # "Consumer Protection Act Section 35"
            r'([A-Za-z\s,]+(?:Act|Sanhita|Code))\s+Section\s+(\d+(?:\(\w+\))*)',
            # "Section 318 BNS" or "Section 10 MTA"
            r'Section\s+(\d+(?:\(\w+\))*)\s+(BNS|MTA|CPA|IPC|CrPC)\b'
        ]

        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                groups = match.groups()
                if len(groups) == 2:
                    # Determine which group is section vs act
                    if re.match(r'^\d', groups[0]):
                        sec_num, raw_act = groups[0], groups[1]
                    else:
                        raw_act, sec_num = groups[0], groups[1]
                    
                    citations.append({
                        "raw_mention": match.group(0),
                        "section": sec_num.strip(),
                        "raw_act": raw_act.strip()
                    })

        return citations

    def verify_document(self, text: str) -> Dict[str, Any]:
        """
        Cross-checks all extracted citations against the registry.
        Flags hallucinations and calculates verification score.
        """
        extracted = self.extract_citations(text)
        verified = []
        hallucinated = []
        unrecognized_acts = []

        seen_keys = set()

        for c in extracted:
            sec = c["section"]
            act_key, canon_name = self._normalize_act_name(c["raw_act"])
            dedup_key = f"{act_key}_{sec}"

            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            if not act_key:
                unrecognized_acts.append({
                    "citation": c["raw_mention"],
                    "section": sec,
                    "reason": f"Statute '{c['raw_act']}' is not in the verified Indian registry."
                })
                continue

            valid_sections = self.registry[act_key]["valid_sections"]
            
            # Check base section (e.g. '2' if '2(11)')
            base_sec = sec.split('(')[0]
            
            if sec in valid_sections or base_sec in valid_sections:
                title = valid_sections.get(sec) or valid_sections.get(base_sec)
                verified.append({
                    "citation": c["raw_mention"],
                    "section": sec,
                    "act": canon_name,
                    "title": title,
                    "status": "VERIFIED"
                })
            else:
                hallucinated.append({
                    "citation": c["raw_mention"],
                    "section": sec,
                    "act": canon_name,
                    "reason": f"Section {sec} does not exist in {canon_name}.",
                    "status": "HALLUCINATED"
                })

        total = len(verified) + len(hallucinated)
        pass_rate = (len(verified) / total * 100) if total > 0 else 100.0

        return {
            "total_citations_analyzed": total,
            "verified_count": len(verified),
            "hallucination_count": len(hallucinated),
            "unrecognized_count": len(unrecognized_acts),
            "verification_accuracy_percent": round(pass_rate, 1),
            "passed_verification": len(hallucinated) == 0,
            "verified_citations": verified,
            "hallucinated_citations": hallucinated,
            "unrecognized_acts": unrecognized_acts
        }
