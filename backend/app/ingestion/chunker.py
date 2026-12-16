from dataclasses import dataclass

from app.ingestion.cleaner import clean_and_scan_text
from app.ingestion.parsers import ParsedSegment


@dataclass(slots=True)
class DocumentChunk:
    text: str
    user_id: str
    project_id: str
    file_id: str
    file_name: str
    domain: str
    page_or_sheet: str
    chunk_index: int
    injection_flagged: bool


def _recursive_split(text: str, chunk_size: int = 750, overlap: int = 120) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    separators = ["\n\n", "\n", ". ", " "]
    pieces: list[str] = [text]
    for sep in separators:
        next_pieces: list[str] = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                next_pieces.append(piece)
            else:
                parts = piece.split(sep)
                current = ""
                for idx, part in enumerate(parts):
                    candidate = f"{current}{sep}{part}" if current else part
                    if len(candidate) <= chunk_size:
                        current = candidate
                    else:
                        if current:
                            next_pieces.append(current)
                        current = part
                if current:
                    next_pieces.append(current)
        pieces = next_pieces
        if all(len(p) <= chunk_size for p in pieces):
            break

    # Hard-split any remaining oversized piece (e.g. long unbroken token)
    normalized: list[str] = []
    for piece in pieces:
        if len(piece) <= chunk_size:
            normalized.append(piece)
        else:
            step = max(1, chunk_size - overlap)
            for start in range(0, len(piece), step):
                normalized.append(piece[start : start + chunk_size])

    # Add light overlap between consecutive chunks from the same segment
    if overlap <= 0 or len(normalized) <= 1:
        return [c.strip() for c in normalized if c.strip()]

    overlapped: list[str] = [normalized[0].strip()]
    for i in range(1, len(normalized)):
        prev_tail = normalized[i - 1][-overlap:].strip()
        merged = f"{prev_tail} {normalized[i]}".strip() if prev_tail else normalized[i].strip()
        overlapped.append(merged)
    return [c for c in overlapped if c]


def build_chunks(
    segments: list[ParsedSegment],
    *,
    user_id: str,
    project_id: str,
    file_id: str,
    file_name: str,
    domain: str,
    chunk_size: int = 1100,
    overlap: int = 150,
) -> tuple[list[DocumentChunk], bool]:
    chunks: list[DocumentChunk] = []
    any_injection = False
    chunk_idx = 0

    for seg in segments:
        cleaned, flagged = clean_and_scan_text(seg.text)
        if flagged:
            any_injection = True
        if not cleaned:
            continue

        for sub_text in _recursive_split(cleaned, chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                DocumentChunk(
                    text=sub_text,
                    user_id=user_id,
                    project_id=project_id,
                    file_id=file_id,
                    file_name=file_name,
                    domain=domain,
                    page_or_sheet=seg.page_or_sheet,
                    chunk_index=chunk_idx,
                    injection_flagged=flagged,
                )
            )
            chunk_idx += 1

    return chunks, any_injection
