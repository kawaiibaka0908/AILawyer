"""
Section-Aware Legal Chunker for AI Lawyer.
Decomposes statutory Acts into atomic, legally coherent section units with provisos intact.
"""

import re
import json
from typing import List, Dict, Any
from pathlib import Path


class LegalSectionChunker:
    """Chunks statutory legal documents by Section boundaries rather than naive character counts."""

    def __init__(self, domain: str = "general", act_name: str = "Indian Statute"):
        self.domain = domain
        self.act_name = act_name

    def extract_sections(self, raw_text: str) -> List[Dict[str, Any]]:
        """
        Splits statutory text using Section header regex while keeping 
        provisos, sub-sections, and explanations unified within the section chunk.
        """
        # Pattern matching: 'Section 35. Title —' or '35. Title.—' or 'Section 35 -'
        section_pattern = re.compile(
            r'(?:^|\n)(?:Section\s+)?(\d+[A-Z]?)\.\s*([^\n—\-]+)[—\-]([\s\S]*?)(?=(?:\n(?:Section\s+)?\d+[A-Z]?\.\s*[^\n—\-]+[—\-])|\Z)',
            re.MULTILINE
        )

        chunks = []
        current_chapter = "General Provisions"

        # Track chapters
        lines = raw_text.split('\n')
        for match in section_pattern.finditer(raw_text):
            sec_num = match.group(1).strip()
            sec_title = match.group(2).strip()
            sec_body = match.group(3).strip()

            # Clean whitespace
            sec_body_clean = re.sub(r'\s+', ' ', sec_body)

            # Detect key legal clauses inside the section
            has_proviso = "provided that" in sec_body_clean.lower()
            has_limitation = bool(re.search(r'\b(?:limitation|within\s+(?:\d+|two|three|one)\s+(?:years?|months?|days?))\b', sec_body_clean.lower()))
            has_penalty = bool(re.search(r'\b(?:imprisonment|fine|penalty|punished)\b', sec_body_clean.lower()))

            full_content = f"Section {sec_num}: {sec_title}\n\n{sec_body_clean}"

            chunk_meta = {
                "chunk_id": f"{self.act_name.lower().replace(' ', '_')}_sec_{sec_num}",
                "act_name": self.act_name,
                "section_number": sec_num,
                "section_title": sec_title,
                "domain": self.domain,
                "has_proviso": has_proviso,
                "has_limitation": has_limitation,
                "has_penalty": has_penalty,
                "content": full_content
            }
            chunks.append(chunk_meta)

        return chunks

    def process_file(self, input_path: str, output_path: str = None) -> List[Dict[str, Any]]:
        """Reads raw statutory text file and exports structured section chunks as JSON."""
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
            raw_text = f.read()

        chunks = self.extract_sections(raw_text)

        if output_path:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, 'w', encoding='utf-8') as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)

        return chunks
