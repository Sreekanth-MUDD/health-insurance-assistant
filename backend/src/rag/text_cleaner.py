"""
Enterprise Text Cleaner and Preprocessing Module for Insurance Policy & Clinical Documents.

Provides standardization, whitespace normalization, boilerplate header/footer removal,
logo/copyright noise stripping, and section boundary detection with diagnostic metrics.
"""

import re
from typing import List, Dict, Any, Tuple


class TextCleaner:
    """
    Standardizes document text prior to semantic chunking and embedding.
    Strips enterprise PDF/DOCX noise, page headers/footers, and reports cleaning diagnostics.
    """

    @staticmethod
    def clean_text(raw_text: str) -> str:
        cleaned, _ = TextCleaner.clean_text_with_diagnostics(raw_text)
        return cleaned

    @staticmethod
    def clean_text_with_diagnostics(raw_text: str) -> Tuple[str, Dict[str, int]]:
        if not raw_text:
            return "", {"headers_removed": 0, "footers_removed": 0, "symbols_cleaned": 0, "chars_stripped": 0}

        original_len = len(raw_text)

        # 1. Normalize line breaks and tabs
        text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        # 2. Track & remove boilerplate page headers, logos, document control IDs
        headers_count = 0

        header_patterns = [
            r'(?i)^\s*page\s+\d+\s+of\s+\d+\s*$',
            r'(?i)^\s*confidential\s+-\s+for\s+internal\s+use\s+only\s*$',
            r'(?i)^\s*confidential\s+health\s+plan\s+inc\.?\s*$',
            r'(?i)^\s*document\s+control\s+id:\s*[\w-]+\s*$',
            r'(?i)^\s*\[LOGO:\s*[^\]]+\]\s*$',
            r'(?i)^\s*enterprise\s+medical\s+policy\s+manual\s*$'
        ]

        for pat in header_patterns:
            matches = len(re.findall(pat, text, flags=re.MULTILINE))
            headers_count += matches
            text = re.sub(pat, '', text, flags=re.MULTILINE)

        # 3. Track & remove page footers and copyright disclaimers
        footers_count = 0
        footer_patterns = [
            r'(?i)^\s*copyright\s+©?\s*\d{4}.*all\s+rights\s+reserved\.?\s*$',
            r'(?i)^\s*do\s+not\s+distribute\s+without\s+authorization\.?\s*$',
            r'(?i)^\s*page\s+\d+\s*$'
        ]

        for pat in footer_patterns:
            matches = len(re.findall(pat, text, flags=re.MULTILINE))
            footers_count += matches
            text = re.sub(pat, '', text, flags=re.MULTILINE)

        # 4. Clean special Unicode spaces, bullet points, decorative line dividers
        symbols_count = 0
        text = text.replace('\xa0', ' ').replace('\u200b', '')
        
        dividers = len(re.findall(r'^[=\-*_]{3,}$', text, flags=re.MULTILINE))
        symbols_count += dividers
        text = re.sub(r'^[=\-*_]{3,}$', '', text, flags=re.MULTILINE)

        text = re.sub(r'[\u2022\u2023\u25E6\u2043\u2219]', '-', text)

        # 5. Collapse 3+ consecutive newlines into 2
        text = re.sub(r'\n{3,}', '\n\n', text)

        # 6. Strip leading/trailing whitespace per line
        lines = [line.strip() for line in text.split('\n')]
        cleaned_text = '\n'.join(lines).strip()

        diagnostics = {
            "headers_removed": headers_count,
            "footers_removed": footers_count,
            "symbols_cleaned": symbols_count,
            "chars_stripped": max(0, original_len - len(cleaned_text))
        }

        return cleaned_text, diagnostics

    @staticmethod
    def extract_sections(cleaned_text: str) -> List[Tuple[str, str]]:
        lines = cleaned_text.split('\n')
        sections: List[Tuple[str, str]] = []

        current_heading = "General"
        current_lines: List[str] = []

        heading_pattern = re.compile(
            r'^(?:SECTION\s+\d+|SECTION\s+[A-Z]|POLICY\s+STATEMENT|MEDICAL\s+NECESSITY|EXCLUSIONS|CODING|COVERAGE\s+CRITERIA|\d+\.\d+.*|[A-Z\s]{4,}:)',
            re.IGNORECASE
        )

        for line in lines:
            line_str = line.strip()
            if not line_str:
                continue

            if heading_pattern.match(line_str) or (line_str.isupper() and len(line_str) < 60):
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines)))
                    current_lines = []
                current_heading = line_str
            else:
                current_lines.append(line_str)

        if current_lines:
            sections.append((current_heading, "\n".join(current_lines)))

        return sections
