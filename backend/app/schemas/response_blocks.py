import json
import re
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, ValidationError


class SummaryBlock(BaseModel):
    type: Literal["summary"] = "summary"
    text: str = Field(min_length=1)


class BulletsBlock(BaseModel):
    type: Literal["bullets"] = "bullets"
    title: str | None = None
    items: list[str] = Field(min_length=1)


class TableBlock(BaseModel):
    type: Literal["table"] = "table"
    title: str | None = None
    columns: list[str] = Field(min_length=1)
    rows: list[list[str]] = Field(default_factory=list)


class ComparisonOption(BaseModel):
    name: str
    pros: list[str] = Field(default_factory=list)
    cons: list[str] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)


class ComparisonBlock(BaseModel):
    type: Literal["comparison"] = "comparison"
    title: str | None = None
    options: list[ComparisonOption] = Field(min_length=1)
    verdict: str | None = None


class StepsBlock(BaseModel):
    type: Literal["steps"] = "steps"
    title: str | None = None
    steps: list[str] = Field(min_length=1)


class CitationItem(BaseModel):
    source: str
    location: str = ""
    url: str | None = None
    snippet: str | None = None


class CitationsBlock(BaseModel):
    type: Literal["citations"] = "citations"
    items: list[CitationItem] = Field(default_factory=list)


class SuggestionsBlock(BaseModel):
    type: Literal["suggestions"] = "suggestions"
    items: list[str] = Field(default_factory=list)


class ConfidenceBlock(BaseModel):
    type: Literal["confidence"] = "confidence"
    level: Literal["high", "medium", "low"]
    score: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class DisclaimerBlock(BaseModel):
    type: Literal["disclaimer"] = "disclaimer"
    domain: str = "general"
    text: str


ResponseBlock = Annotated[
    Union[
        SummaryBlock,
        BulletsBlock,
        TableBlock,
        ComparisonBlock,
        StepsBlock,
        CitationsBlock,
        SuggestionsBlock,
        ConfidenceBlock,
        DisclaimerBlock,
    ],
    Field(discriminator="type"),
]


class BotStructuredResponse(BaseModel):
    blocks: list[ResponseBlock] = Field(min_length=1)


_STEP_NUM_PREFIX_RE = re.compile(r"^\s*\d+[\.\)\:]\s+")
_FENCE_START_RE = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_FENCE_END_RE = re.compile(r"\s*```$")
_JSON_LOOKALIKE_LINE_RE = re.compile(r"^[\[\]\{\},]+$")
_DEFAULT_EXCLUDED_TYPES = {"citations", "suggestions", "confidence", "disclaimer"}


_RESERVED_JSON_KEYS = {
    "type",
    "summary",
    "bullet",
    "bullets",
    "list",
    "step",
    "steps",
    "title",
    "item",
    "items",
    "text",
    "content",
    "blocks",
    "paragraph",
    "point",
    "points",
    "table",
    "comparison",
    "columns",
    "rows",
    "options",
    "verdict",
    "rationale",
    "domain",
    "level",
    "source",
    "location",
    "snippet",
}


def _normalize_block_dict(block: dict[str, Any]) -> dict[str, Any]:
    raw_type = str(block.get("type", "")).strip().lower()
    if raw_type in {"bullet", "list", "points"}:
        items_val = (
            block.get("items")
            or block.get("bullets")
            or block.get("points")
            or block.get("content")
            or block.get("text")
        )
        if isinstance(items_val, str):
            items_list = [ln.strip(" -*\t") for ln in items_val.splitlines() if ln.strip()]
        elif isinstance(items_val, list):
            items_list = [str(it).strip() for it in items_val if str(it).strip()]
        else:
            items_list = []
        block = {**block, "type": "bullets", "items": items_list}
    elif raw_type in {"paragraph", "text"}:
        txt_val = block.get("text") or block.get("content") or block.get("summary") or ""
        block = {**block, "type": "summary", "text": str(txt_val).strip()}
    elif raw_type == "summary" and not block.get("text") and block.get("content"):
        block = {**block, "text": str(block["content"]).strip()}
    elif raw_type == "step":
        steps_val = block.get("steps") or block.get("items") or block.get("content")
        if isinstance(steps_val, str):
            steps_list = [ln.strip() for ln in steps_val.splitlines() if ln.strip()]
        elif isinstance(steps_val, list):
            steps_list = [str(st).strip() for st in steps_val if str(st).strip()]
        else:
            steps_list = []
        block = {**block, "type": "steps", "steps": steps_list}
    elif raw_type == "bullets" and not block.get("items"):
        alt = block.get("content") or block.get("bullets") or block.get("points") or block.get("text")
        if isinstance(alt, list):
            block = {**block, "items": [str(it).strip() for it in alt if str(it).strip()]}
        elif isinstance(alt, str) and alt.strip():
            block = {**block, "items": [ln.strip(" -*\t") for ln in alt.splitlines() if ln.strip()]}

    btype = block.get("type")
    if btype == "steps" and isinstance(block.get("steps"), list):
        cleaned_steps = [
            _STEP_NUM_PREFIX_RE.sub("", str(step)).strip()
            for step in block["steps"]
            if str(step).strip()
        ]
        block = {**block, "steps": cleaned_steps}
    elif btype == "bullets" and isinstance(block.get("items"), list):
        cleaned_items = [str(item).strip() for item in block["items"] if str(item).strip()]
        title = block.get("title")
        if isinstance(title, str) and title.strip().lower() in {"", "details", "key points", "summary"}:
            title = None
        block = {**block, "title": title, "items": cleaned_items}
    return block


def _decode_first_json_value(raw_text: str) -> Any | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = _FENCE_START_RE.sub("", text)
        text = _FENCE_END_RE.sub("", text).strip()

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, (dict, list)):
                return obj
        except json.JSONDecodeError:
            continue
    return None


_MD_TABLE_SEP_RE = re.compile(r"^\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$")
_SYNTHETIC_LABEL_RE = re.compile(
    r"^(?:\*\*|###\s*)?(summary|key findings|overview|details)\s*:?(?:\*\*)?\s*:?\s*$",
    re.IGNORECASE,
)
_SUMMARY_INLINE_PREFIX_RE = re.compile(
    r"^(?:\*\*)?Summary\s*:?(?:\*\*)?\s*:?\s*",
    re.IGNORECASE,
)


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _plain_text_to_blocks(raw_text: str) -> list[dict[str, Any]]:
    """Convert plain prose/markdown (or partial truncated JSON) into clean conversational blocks."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = _FENCE_START_RE.sub("", text)
        text = _FENCE_END_RE.sub("", text).strip()

    # Handle partial/truncated JSON payloads gracefully instead of leaking brackets or key names
    if text.lstrip().startswith(("[", "{")) and '"type"' in text:
        extracted_texts = re.findall(r'"(?:text|content|summary)"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        extracted_items = [
            m
            for m in re.findall(r'"([^"\n]{3,})"(?!\s*:)', text)
            if m.strip().lower() not in _RESERVED_JSON_KEYS
            and m not in extracted_texts
        ]
        blocks: list[dict[str, Any]] = []
        if extracted_texts:
            try:
                first_txt = json.loads(f'"{extracted_texts[0]}"')
            except json.JSONDecodeError:
                first_txt = extracted_texts[0]
            if first_txt.strip():
                blocks.append({"type": "summary", "text": first_txt.strip()})
        if extracted_items:
            cleaned_items: list[str] = []
            for item in extracted_items[:8]:
                try:
                    val = json.loads(f'"{item}"')
                except json.JSONDecodeError:
                    val = item
                val = val.strip()
                if val and not _JSON_LOOKALIKE_LINE_RE.match(val):
                    cleaned_items.append(val)
            if cleaned_items:
                blocks.append({"type": "bullets", "title": None, "items": cleaned_items})
        if blocks:
            return blocks

    # Unescape literal escaped newlines if model wrapped prose inside JSON string
    if "\\n" in text and text.count("\n") <= 1:
        text = text.replace("\\n", "\n")

    blocks = []
    para_lines: list[str] = []
    bullet_items: list[str] = []
    step_items: list[str] = []
    table_lines: list[str] = []
    pending_table_title: str | None = None

    def _flush_para() -> None:
        if para_lines:
            joined = " ".join(para_lines).strip()
            joined = _SUMMARY_INLINE_PREFIX_RE.sub("", joined).strip()
            if joined and not _SYNTHETIC_LABEL_RE.match(joined):
                blocks.append({"type": "summary", "text": joined})
            para_lines.clear()

    def _flush_lists() -> None:
        if bullet_items:
            blocks.append({"type": "bullets", "title": None, "items": bullet_items.copy()})
            bullet_items.clear()
        if step_items:
            blocks.append({"type": "steps", "title": None, "steps": step_items.copy()})
            step_items.clear()

    def _flush_table() -> None:
        nonlocal pending_table_title
        if not table_lines:
            return
        rows_raw = [_split_md_row(ln) for ln in table_lines]
        table_lines.clear()
        if len(rows_raw) >= 2 and _MD_TABLE_SEP_RE.match("|" + "|".join(rows_raw[1]) + "|"):
            cols = rows_raw[0]
            data_rows = rows_raw[2:]
        else:
            cols = rows_raw[0]
            data_rows = rows_raw[1:]
        if cols:
            normalized_rows = [
                r[: len(cols)] + [""] * max(0, len(cols) - len(r))
                for r in data_rows
            ]
            blocks.append(
                {
                    "type": "table",
                    "title": pending_table_title,
                    "columns": cols,
                    "rows": normalized_rows,
                }
            )
        pending_table_title = None

    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            _flush_para()
            _flush_lists()
            _flush_table()
            continue
        if _JSON_LOOKALIKE_LINE_RE.match(line):
            continue
        if _SYNTHETIC_LABEL_RE.match(line):
            _flush_para()
            _flush_lists()
            _flush_table()
            continue
        line = _SUMMARY_INLINE_PREFIX_RE.sub("", line).strip()
        if not line:
            continue

        # Detect markdown table block
        if line.startswith("|") and "|" in line[1:]:
            _flush_lists()
            if para_lines and len(para_lines) == 1 and len(para_lines[0]) <= 80:
                pending_table_title = para_lines.pop().strip("*:# ")
            else:
                _flush_para()
            table_lines.append(line)
            continue
        if table_lines:
            _flush_table()

        if re.match(r"^[-*•]\s+", line):
            _flush_para()
            if step_items:
                _flush_lists()
            bullet_items.append(re.sub(r"^[-*•]\s+", "", line).strip())
        elif re.match(r"^\d+[\.\)]\s+", line):
            _flush_para()
            if bullet_items:
                _flush_lists()
            step_items.append(_STEP_NUM_PREFIX_RE.sub("", line).strip())
        else:
            _flush_lists()
            para_lines.append(line)

    _flush_table()
    _flush_para()
    _flush_lists()

    return blocks or [{"type": "summary", "text": "I could not generate an answer from the available sources."}]


def parse_structured_blocks(
    raw_text: str,
    *,
    excluded_types: set[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Parse LLM structured output supporting {"blocks": [...]}, top-level [...],
    string blocks inside "blocks", or single block objects, normalizing steps/bullets/tables.
    """
    excluded = _DEFAULT_EXCLUDED_TYPES if excluded_types is None else excluded_types
    decoded = _decode_first_json_value(raw_text)

    candidate_items: list[Any] = []
    if isinstance(decoded, dict):
        blocks_val = decoded.get("blocks")
        if isinstance(blocks_val, list):
            candidate_items = blocks_val
        elif isinstance(blocks_val, str) and blocks_val.strip():
            candidate_items = [blocks_val]
        elif isinstance(decoded.get("type"), str):
            candidate_items = [decoded]
    elif isinstance(decoded, list):
        candidate_items = decoded

    validated_blocks: list[dict[str, Any]] = []
    for item in candidate_items:
        if isinstance(item, str) and item.strip():
            for parsed_blk in _plain_text_to_blocks(item):
                if parsed_blk.get("type") not in excluded:
                    validated_blocks.append(parsed_blk)
            continue
        if not isinstance(item, dict):
            continue
        normalized = _normalize_block_dict(item)
        try:
            parsed = BotStructuredResponse(blocks=[normalized])
        except ValidationError:
            continue
        for blk in parsed.blocks:
            if blk.type not in excluded:
                validated_blocks.append(_normalize_block_dict(blk.model_dump()))

    if validated_blocks:
        return validated_blocks

    return _plain_text_to_blocks(raw_text)


def blocks_to_markdown(blocks: list[dict]) -> str:
    """Render structured response blocks into readable plain-text/Markdown fallback."""
    parts: list[str] = []
    for blk in blocks:
        btype = blk.get("type")
        if btype == "summary":
            parts.append(blk.get("text", ""))
        elif btype == "bullets":
            if blk.get("title"):
                parts.append(f"**{blk['title']}**")
            parts.extend(f"- {item}" for item in blk.get("items", []))
        elif btype == "table":
            if blk.get("title"):
                parts.append(f"**{blk['title']}**")
            cols = blk.get("columns", [])
            if cols:
                parts.append("| " + " | ".join(cols) + " |")
                parts.append("| " + " | ".join(["---"] * len(cols)) + " |")
                for row in blk.get("rows", []):
                    padded = row[: len(cols)] + [""] * max(0, len(cols) - len(row))
                    parts.append("| " + " | ".join(str(c) for c in padded) + " |")
        elif btype == "comparison":
            if blk.get("title"):
                parts.append(f"**{blk['title']}**")
            for opt in blk.get("options", []):
                parts.append(f"**{opt.get('name', 'Option')}**")
                if opt.get("pros"):
                    parts.append("Pros: " + "; ".join(opt["pros"]))
                if opt.get("cons"):
                    parts.append("Cons: " + "; ".join(opt["cons"]))
            if blk.get("verdict"):
                parts.append(f"**Verdict:** {blk['verdict']}")
        elif btype == "steps":
            if blk.get("title"):
                parts.append(f"**{blk['title']}**")
            for i, step in enumerate(blk.get("steps", []), start=1):
                clean_step = _STEP_NUM_PREFIX_RE.sub("", str(step)).strip()
                parts.append(f"{i}. {clean_step}")
    return "\n\n".join(p for p in parts if p).strip()
