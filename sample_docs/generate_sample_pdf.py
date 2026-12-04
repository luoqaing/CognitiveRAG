"""Generates a realistic multi-section technical PDF with headings, lists, and tables for testing."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_sample_pdf(output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1Custom", parent=styles["Heading1"], fontSize=18, spaceAfter=10)
    h2 = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=14, spaceAfter=6)
    body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=10.5, leading=15, spaceAfter=8)

    story = [
        Paragraph("CognitiveRAG Architecture & Retrieval Engineering Guide", h1),
        Paragraph(
            "This technical guide documents a multi-dimensional cognitive memory and high-precision RAG "
            "assistant built for deep document-level learning across complex PDF documents.",
            body,
        ),
        Paragraph("1. Bionic Cognitive Memory System", h2),
        Paragraph(
            "The bionic cognitive memory architecture organizes agent knowledge into three interacting tiers: "
            "Working Memory for short-term dialogue focus, Episodic Memory for timestamped Q&A study traces "
            "linked chronologically in Neo4j via NEXT_EPISODE edges, and Semantic Memory for consolidated "
            "core concepts and typed logical relations stored across Qdrant and Neo4j.",
            body,
        ),
        Paragraph("2. High-Fidelity PDF Parsing & Semantic Chunking", h2),
        Paragraph(
            "Unstructured layout recognition and PyMuPDF structural analysis convert complex multi-section "
            "PDF files into clean Markdown preserving headings, bullet lists, and data tables. LangChain "
            "MarkdownHeaderTextSplitter combined with adjacent-sentence cosine similarity splitting preserves "
            "document hierarchy and prevents orphaned chunks.",
            body,
        ),
        Paragraph("3. Hybrid Retrieval Performance Comparison", h2),
        Paragraph(
            "Combining BM25 lexical matching with Qdrant dense vector search through Reciprocal Rank Fusion "
            "(RRF), Multi-Query Expansion (MQE), and Hypothetical Document Embeddings (HyDE) suppresses "
            "hallucinations and significantly improves Ragas evaluation metrics.",
            body,
        ),
        Spacer(1, 8),
        Table(
            [
                ["Pipeline", "Context Precision", "Faithfulness", "Answer Relevancy"],
                ["Baseline Vector RAG", "0.62", "0.78", "0.76"],
                ["CognitiveRAG Hybrid + MQE + HyDE", "0.91", "0.94", "0.90"],
            ],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            ),
        ),
    ]
    doc.build(story)
    return output_path


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "cognitive_rag_guide.pdf"
    generate_sample_pdf(out)
    print(f"Generated sample PDF: {out}")
