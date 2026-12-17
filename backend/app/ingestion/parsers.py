import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from openpyxl import load_workbook

from app.core.config import get_settings


@dataclass(slots=True)
class ParsedSegment:
    text: str
    page_or_sheet: str


def parse_pdf(file_path: Path) -> list[ParsedSegment]:
    segments: list[ParsedSegment] = []
    reader = PdfReader(str(file_path))
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            segments.append(ParsedSegment(text=text, page_or_sheet=f"Page {page_idx}"))
    return segments


def _table_to_markdown(table: Table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [cell.text.replace("\n", " ").strip() for cell in row.cells]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    header = "| " + " | ".join(rows[0]) + " |"
    sep = "| " + " | ".join(["---"] * len(rows[0])) + " |"
    body = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join([header, sep, *body])


def parse_docx(file_path: Path) -> list[ParsedSegment]:
    doc = Document(str(file_path))
    segments: list[ParsedSegment] = []
    current_heading = "Document"
    buffer: list[str] = []

    def flush_segment() -> None:
        nonlocal buffer
        joined = "\n\n".join(part for part in buffer if part.strip()).strip()
        if joined:
            segments.append(ParsedSegment(text=joined, page_or_sheet=current_heading))
        buffer = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.startswith("Heading"):
                flush_segment()
                current_heading = text[:80]
            buffer.append(text)
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            md = _table_to_markdown(tbl)
            if md:
                buffer.append(md)

    flush_segment()
    return segments


def parse_xlsx(file_path: Path, rows_per_segment: int = 25) -> list[ParsedSegment]:
    wb = load_workbook(filename=str(file_path), read_only=True, data_only=True)
    segments: list[ParsedSegment] = []
    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            all_rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                formatted = ["" if v is None else str(v).strip() for v in row]
                if any(formatted):
                    all_rows.append(formatted)
            if not all_rows:
                continue

            headers = all_rows[0]
            data_rows = all_rows[1:] if len(all_rows) > 1 else []
            header_line = "| " + " | ".join(headers) + " |"
            sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"

            if not data_rows:
                segments.append(
                    ParsedSegment(
                        text=f"Sheet: {sheet_name}\n{header_line}\n{sep_line}",
                        page_or_sheet=f"Sheet: {sheet_name} (header)",
                    )
                )
                continue

            for start in range(0, len(data_rows), rows_per_segment):
                batch = data_rows[start : start + rows_per_segment]
                end = start + len(batch)
                lines = [
                    f"Sheet: {sheet_name} (rows {start + 2}-{end + 1})",
                    header_line,
                    sep_line,
                ]
                for row_vals in batch:
                    padded = row_vals[: len(headers)] + [""] * max(0, len(headers) - len(row_vals))
                    lines.append("| " + " | ".join(padded) + " |")
                segments.append(
                    ParsedSegment(
                        text="\n".join(lines),
                        page_or_sheet=f"Sheet: {sheet_name} (rows {start + 2}-{end + 1})",
                    )
                )
    finally:
        wb.close()
    return segments


async def parse_image_with_groq_vision(file_path: Path, ext: str) -> list[ParsedSegment]:
    settings = get_settings()
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY is required to run OCR/description on uploaded images.")

    mime = "image/png" if ext == ".png" else "image/jpeg"
    b64 = base64.b64encode(file_path.read_bytes()).decode("ascii")
    llm = ChatGroq(
        model=settings.groq_model_vision,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=2048,
    )
    prompt = (
        "Extract all readable text (OCR), tables, numbers, code, diagrams, dates, and visual details "
        "from this image accurately for the project knowledge base. Format tables as Markdown. "
        "Mask sensitive government IDs, payment card numbers, or full bank account numbers with [REDACTED]."
    )
    msg = HumanMessage(
        content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    )
    response = await llm.ainvoke([msg])
    text = response.content if isinstance(response.content, str) else str(response.content)
    text = text.strip()
    if not text:
        return []
    return [ParsedSegment(text=text, page_or_sheet="Image OCR")]


async def parse_file(file_path: Path, ext: str) -> list[ParsedSegment]:
    ext = ext.lower()
    if ext == ".pdf":
        return await asyncio.to_thread(parse_pdf, file_path)
    if ext == ".docx":
        return await asyncio.to_thread(parse_docx, file_path)
    if ext == ".xlsx":
        return await asyncio.to_thread(parse_xlsx, file_path)
    if ext in {".png", ".jpg", ".jpeg"}:
        return await parse_image_with_groq_vision(file_path, ext)
    raise ValueError(f"Unsupported extension: {ext}")
