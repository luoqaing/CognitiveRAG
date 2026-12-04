"""High-fidelity document parser supporting Unstructured, PyMuPDF layout analysis, and Markdown.

Extracts complex PDF layouts (multi-level headings, tables, lists, multi-page structure)
into clean, hierarchy-preserving Markdown ready for semantic chunking.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple

from cognitiverag.models import ParsedDocument, ParsedSection


class HighFidelityDocumentParser:
    """Structure-aware parser preferring Unstructured -> PyMuPDF4LLM/PyMuPDF -> PyPDF."""

    def __init__(self, prefer_unstructured: bool = True) -> None:
        self.prefer_unstructured = prefer_unstructured

    def parse_file(self, file_path: Path, title: Optional[str] = None) -> ParsedDocument:
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        doc_title = title or path.stem.replace("_", " ").replace("-", " ").title()
        suffix = path.suffix.lower()

        if suffix in {".md", ".markdown", ".txt"}:
            raw = path.read_text(encoding="utf-8", errors="replace")
            return self.parse_markdown(raw, title=doc_title, source_path=str(path))

        if suffix == ".pdf":
            if self.prefer_unstructured:
                unstructured_doc = self._try_parse_with_unstructured(path, doc_title)
                if unstructured_doc is not None:
                    return unstructured_doc
            pymupdf_doc = self._try_parse_with_pymupdf(path, doc_title)
            if pymupdf_doc is not None:
                return pymupdf_doc
            return self._parse_with_pypdf(path, doc_title)

        # Fallback: treat as UTF-8 text
        raw = path.read_text(encoding="utf-8", errors="replace")
        return self.parse_markdown(raw, title=doc_title, source_path=str(path))

    def parse_markdown(
        self,
        markdown_text: str,
        title: str,
        source_path: str = "<memory>",
    ) -> ParsedDocument:
        sections: List[ParsedSection] = []
        heading_stack: List[Tuple[int, str]] = []
        buffer: List[str] = []
        current_level = 1

        def _flush() -> None:
            body = "\n".join(buffer).strip()
            if body:
                sections.append(
                    ParsedSection(
                        heading_path=[h for _, h in heading_stack] or [title],
                        level=current_level,
                        page_number=1,
                        element_type="Table" if "|" in body and "---" in body else "NarrativeText",
                        content=body,
                    )
                )
            buffer.clear()

        for line in markdown_text.splitlines():
            m = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
            if m:
                _flush()
                lvl = len(m.group(1))
                text = m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, text))
                current_level = lvl
            else:
                buffer.append(line)
        _flush()

        return ParsedDocument(
            title=title,
            source_path=source_path,
            parser_backend="markdown",
            page_count=1,
            markdown=markdown_text,
            sections=sections,
        )

    def _try_parse_with_unstructured(self, path: Path, title: str) -> Optional[ParsedDocument]:
        """Use Unstructured partition_pdf when installed for high-fidelity layout recognition."""
        try:
            from unstructured.partition.pdf import partition_pdf  # type: ignore
        except ImportError:
            return None

        try:
            elements = partition_pdf(
                filename=str(path),
                strategy="auto",
                infer_table_structure=True,
            )
        except Exception:
            return None

        md_lines: List[str] = [f"# {title}", ""]
        sections: List[ParsedSection] = []
        heading_stack: List[str] = [title]
        max_page = 1

        for el in elements:
            cat = getattr(el, "category", "NarrativeText")
            text = str(el).strip()
            if not text:
                continue
            meta = getattr(el, "metadata", None)
            page_num = getattr(meta, "page_number", 1) or 1
            max_page = max(max_page, int(page_num))

            if cat == "Title":
                heading_stack = [title, text]
                md_lines.extend(["", f"## {text}", ""])
                sections.append(
                    ParsedSection(
                        heading_path=list(heading_stack),
                        level=2,
                        page_number=page_num,
                        element_type="Title",
                        content=text,
                    )
                )
            elif cat == "Table":
                md_lines.extend(["", text, ""])
                sections.append(
                    ParsedSection(
                        heading_path=list(heading_stack),
                        level=len(heading_stack),
                        page_number=page_num,
                        element_type="Table",
                        content=text,
                    )
                )
            elif cat == "ListItem":
                md_lines.append(f"- {text}")
                sections.append(
                    ParsedSection(
                        heading_path=list(heading_stack),
                        level=len(heading_stack),
                        page_number=page_num,
                        element_type="ListItem",
                        content=text,
                    )
                )
            else:
                md_lines.extend([text, ""])
                sections.append(
                    ParsedSection(
                        heading_path=list(heading_stack),
                        level=len(heading_stack),
                        page_number=page_num,
                        element_type=cat,
                        content=text,
                    )
                )

        return ParsedDocument(
            title=title,
            source_path=str(path),
            parser_backend="unstructured",
            page_count=max_page,
            markdown="\n".join(md_lines).strip() + "\n",
            sections=sections,
        )

    def _try_parse_with_pymupdf(self, path: Path, title: str) -> Optional[ParsedDocument]:
        """Layout-aware PDF -> Markdown parser using PyMuPDF font metrics & table detection."""
        try:
            import pymupdf as fitz  # PyMuPDF
        except ImportError:
            return None

        doc = fitz.open(str(path))
        try:
            # First pass: determine median body font size across the document
            font_sizes: List[float] = []
            for page in doc:
                data = page.get_text("dict")
                for blk in data.get("blocks", []):
                    for ln in blk.get("lines", []):
                        for sp in ln.get("spans", []):
                            if sp.get("text", "").strip():
                                font_sizes.append(float(sp.get("size", 10.0)))
            font_sizes.sort()
            body_size = font_sizes[len(font_sizes) // 2] if font_sizes else 10.5

            md_lines: List[str] = []
            sections: List[ParsedSection] = []
            heading_stack: List[Tuple[int, str]] = []

            for page_idx, page in enumerate(doc, start=1):
                # Extract tables on this page if present
                table_md_blocks: List[str] = []
                try:
                    tabs = page.find_tables()
                    for tab in tabs.tables:
                        rows = tab.extract()
                        if rows and len(rows) >= 2:
                            header = [str(c or "").replace("\n", " ").strip() for c in rows[0]]
                            md_tab = [
                                "| " + " | ".join(header) + " |",
                                "| " + " | ".join(["---"] * len(header)) + " |",
                            ]
                            for row in rows[1:]:
                                vals = [str(c or "").replace("\n", " ").strip() for c in row]
                                md_tab.append("| " + " | ".join(vals) + " |")
                            table_md_blocks.append("\n".join(md_tab))
                except Exception:
                    pass

                data = page.get_text("dict")
                para_buf: List[str] = []

                def _flush_para(p_num: int) -> None:
                    text = " ".join(para_buf).strip()
                    if text:
                        md_lines.extend([text, ""])
                        sections.append(
                            ParsedSection(
                                heading_path=[h for _, h in heading_stack] or [title],
                                level=max(1, len(heading_stack)),
                                page_number=p_num,
                                element_type="NarrativeText",
                                content=text,
                            )
                        )
                    para_buf.clear()

                for blk in data.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    block_lines: List[Tuple[str, float, bool]] = []
                    for ln in blk.get("lines", []):
                        spans = ln.get("spans", [])
                        ln_text = "".join(sp.get("text", "") for sp in spans).strip()
                        if not ln_text:
                            continue
                        avg_sz = sum(float(sp.get("size", body_size)) for sp in spans) / max(1, len(spans))
                        is_bold = any("bold" in str(sp.get("font", "")).lower() or (sp.get("flags", 0) & 16) for sp in spans)
                        block_lines.append((ln_text, avg_sz, is_bold))

                    for ln_text, sz, is_bold in block_lines:
                        is_heading = (
                            (sz >= body_size * 1.18 or (is_bold and sz >= body_size * 1.05 and len(ln_text) < 90))
                            and not ln_text.endswith(".")
                        )
                        if is_heading:
                            _flush_para(page_idx)
                            lvl = 1 if sz >= body_size * 1.45 else (2 if sz >= body_size * 1.2 else 3)
                            while heading_stack and heading_stack[-1][0] >= lvl:
                                heading_stack.pop()
                            heading_stack.append((lvl, ln_text))
                            md_lines.extend(["", f"{'#' * lvl} {ln_text}", ""])
                        elif ln_text.startswith(("-", "•", "* ")):
                            _flush_para(page_idx)
                            item = ln_text.lstrip("-•* ").strip()
                            md_lines.append(f"- {item}")
                            sections.append(
                                ParsedSection(
                                    heading_path=[h for _, h in heading_stack] or [title],
                                    level=max(1, len(heading_stack)),
                                    page_number=page_idx,
                                    element_type="ListItem",
                                    content=item,
                                )
                            )
                        else:
                            para_buf.append(ln_text)
                    _flush_para(page_idx)

                for t_md in table_md_blocks:
                    md_lines.extend(["", t_md, ""])
                    sections.append(
                        ParsedSection(
                            heading_path=[h for _, h in heading_stack] or [title],
                            level=max(1, len(heading_stack)),
                            page_number=page_idx,
                            element_type="Table",
                            content=t_md,
                        )
                    )

            markdown = "\n".join(md_lines).strip()
            if not markdown.startswith("#"):
                markdown = f"# {title}\n\n" + markdown

            return ParsedDocument(
                title=title,
                source_path=str(path),
                parser_backend="pymupdf_layout",
                page_count=len(doc),
                markdown=markdown + "\n",
                sections=sections,
            )
        finally:
            doc.close()

    def _parse_with_pypdf(self, path: Path, title: str) -> ParsedDocument:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        md_parts = [f"# {title}"]
        sections: List[ParsedSection] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            md_parts.append(f"\n## Page {idx}\n\n{text}")
            sections.append(
                ParsedSection(
                    heading_path=[title, f"Page {idx}"],
                    level=2,
                    page_number=idx,
                    element_type="NarrativeText",
                    content=text,
                )
            )
        return ParsedDocument(
            title=title,
            source_path=str(path),
            parser_backend="pypdf",
            page_count=len(reader.pages),
            markdown="\n".join(md_parts) + "\n",
            sections=sections,
        )
