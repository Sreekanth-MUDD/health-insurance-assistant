"""
Enterprise Multi-Format Document Loader Module.

Parses raw PDF, DOCX, and TXT enterprise policy documents into structured page-by-page
representations with page numbers, section metadata, and character stats.
"""

import io
import os
from typing import List, Dict, Any, Union

try:
    import pypdf
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

try:
    import docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False


class DocumentLoader:
    """
    Handles file ingestion and page-level text extraction for PDF, DOCX, and TXT documents.
    """

    @staticmethod
    def load_pdf(file_source: Union[str, bytes, io.BytesIO]) -> List[Dict[str, Any]]:
        """
        Parses PDF file page-by-page using PyPDF.
        """
        if not PYPDF_AVAILABLE:
            raise RuntimeError("pypdf library is not installed.")

        pages_data: List[Dict[str, Any]] = []

        if isinstance(file_source, bytes):
            stream = io.BytesIO(file_source)
            reader = pypdf.PdfReader(stream)
        elif isinstance(file_source, io.BytesIO):
            reader = pypdf.PdfReader(file_source)
        else:
            reader = pypdf.PdfReader(file_source)

        for idx, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            pages_data.append({
                "page_number": idx,
                "text": text,
                "char_count": len(text),
                "word_count": len(text.split())
            })

        return pages_data

    @staticmethod
    def load_docx(file_source: Union[str, bytes, io.BytesIO]) -> List[Dict[str, Any]]:
        """
        Parses DOCX document paragraphs and tables into page/section blocks.
        """
        if not DOCX_AVAILABLE:
            raise RuntimeError("python-docx library is not installed.")

        if isinstance(file_source, bytes):
            stream = io.BytesIO(file_source)
            doc = docx.Document(stream)
        elif isinstance(file_source, io.BytesIO):
            doc = docx.Document(file_source)
        else:
            doc = docx.Document(file_source)

        paragraphs_text = []
        for p in doc.paragraphs:
            if p.text.strip():
                paragraphs_text.append(p.text.strip())

        # Extract text from tables if present
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join([cell.text.strip() for cell in row.cells if cell.text.strip()])
                if row_text:
                    paragraphs_text.append(row_text)

        full_text = "\n\n".join(paragraphs_text)
        
        # Estimate pages based on 300 words per page
        words = full_text.split()
        page_size = 300
        pages_data = []

        for idx in range(0, len(words), page_size):
            page_words = words[idx:idx + page_size]
            page_text = " ".join(page_words)
            pages_data.append({
                "page_number": (idx // page_size) + 1,
                "text": page_text,
                "char_count": len(page_text),
                "word_count": len(page_words)
            })

        if not pages_data:
            pages_data.append({"page_number": 1, "text": full_text, "char_count": len(full_text), "word_count": len(words)})

        return pages_data

    @staticmethod
    def load_txt(file_source: Union[str, bytes, io.BytesIO]) -> List[Dict[str, Any]]:
        """
        Parses TXT files with optional page boundary markers (e.g. === PAGE 1 ===).
        """
        if isinstance(file_source, bytes):
            content = file_source.decode('utf-8', errors='ignore')
        elif isinstance(file_source, io.BytesIO):
            content = file_source.getvalue().decode('utf-8', errors='ignore')
        elif os.path.exists(str(file_source)):
            with open(str(file_source), 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        else:
            content = str(file_source)

        # Check for page markers
        if "=== PAGE" in content or "--- PAGE" in content:
            raw_pages = [p for p in content.split("=== PAGE") if p.strip()]
            pages_data = []
            for idx, page_str in enumerate(raw_pages, 1):
                clean_str = page_str.strip()
                pages_data.append({
                    "page_number": idx,
                    "text": clean_str,
                    "char_count": len(clean_str),
                    "word_count": len(clean_str.split())
                })
            return pages_data

        # Fallback: divide into 400 word pages
        words = content.split()
        page_size = 400
        pages_data = []
        for idx in range(0, max(1, len(words)), page_size):
            page_words = words[idx:idx + page_size]
            page_text = " ".join(page_words)
            pages_data.append({
                "page_number": (idx // page_size) + 1,
                "text": page_text,
                "char_count": len(page_text),
                "word_count": len(page_words)
            })
        return pages_data

    @classmethod
    def load_document(cls, file_source: Union[str, bytes, io.BytesIO], filename: str) -> List[Dict[str, Any]]:
        """
        Auto-detects document format based on file extension and loads pages.
        """
        ext = os.path.splitext(filename)[1].lower()
        if ext == ".pdf":
            return cls.load_pdf(file_source)
        elif ext in [".docx", ".doc"]:
            return cls.load_docx(file_source)
        else:
            return cls.load_txt(file_source)
