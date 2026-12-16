from app.schemas.response_blocks import blocks_to_markdown, parse_structured_blocks


def test_parse_bare_json_array_response():
    raw = """
    [
      {"type": "summary", "text": "Based on the provided text, here is how eligibility works:"},
      {"type": "bullets", "title": "Details", "items": [
        "**Registration before the declaration:** Customers already registered remain eligible.",
        "**Existing approvals:** Approved installations hold a stronger claim."
      ]},
      {"type": "summary", "text": "In short, completing registration while active is key."}
    ]
    """
    blocks = parse_structured_blocks(raw)
    assert len(blocks) == 3
    assert blocks[0] == {"type": "summary", "text": "Based on the provided text, here is how eligibility works:"}
    assert blocks[1]["type"] == "bullets"
    assert blocks[1]["title"] is None  # generic 'Details' suppressed
    assert len(blocks[1]["items"]) == 2
    assert blocks[2]["type"] == "summary"


def test_parse_fenced_blocks_object_and_strips_step_numbers():
    raw = """```json
    {
      "blocks": [
        {"type": "summary", "text": "Follow these password reset steps."},
        {"type": "steps", "title": "Reset Flow", "steps": ["1. Open settings", "2) Click Reset Password", "3: Confirm email"]}
      ]
    }
    ```"""
    blocks = parse_structured_blocks(raw)
    assert len(blocks) == 2
    assert blocks[1]["type"] == "steps"
    assert blocks[1]["steps"] == ["Open settings", "Click Reset Password", "Confirm email"]


def test_parse_truncated_json_fallback_does_not_leak_brackets():
    raw = """[
      {
        "type": "summary",
        "text": "I can guide you through resetting your password safely."
      },
      {
        "type": "bullets",
        "title": "Typical process","""
    blocks = parse_structured_blocks(raw)
    assert blocks[0]["type"] == "summary"
    assert blocks[0]["text"] == "I can guide you through resetting your password safely."
    rendered = blocks_to_markdown(blocks)
    assert "[" not in rendered
    assert "{" not in rendered


def test_parse_plain_text_conversational_fallback():
    raw = (
        "Based on the policy, coverage applies under two conditions:\n\n"
        "- Active registration: Sign up prior to closing.\n"
        "- Verified invoice: Upload the receipt.\n\n"
        "In short, submit your claim early."
    )
    blocks = parse_structured_blocks(raw)
    assert blocks[0]["type"] == "summary"
    assert blocks[1]["type"] == "bullets"
    assert blocks[1]["title"] is None
    assert blocks[2] == {"type": "summary", "text": "In short, submit your claim early."}


def test_simple_language_rules_shared_across_prompts():
    from pathlib import Path
    from app.agents.prompts import SIMPLE_LANGUAGE_RULES

    assert "simple, everyday words" in SIMPLE_LANGUAGE_RULES
    agents_dir = Path(__file__).resolve().parent.parent / "app" / "agents"
    for fname in ("specialists.py", "deep_research_graph.py", "deep_agent.py", "single_rag_agent.py"):
        src = (agents_dir / fname).read_text(encoding="utf-8")
        assert "SIMPLE_LANGUAGE_RULES" in src


def test_normalize_bullet_and_content_aliases():
    raw = """
    {
      "blocks": [
        {"type": "summary", "content": "Here are the main points."},
        {"type": "bullet", "content": ["**Point A:** Clear text.", "**Point B:** Another detail."]}
      ]
    }
    """
    blocks = parse_structured_blocks(raw)
    assert blocks[0] == {"type": "summary", "text": "Here are the main points."}
    assert blocks[1]["type"] == "bullets"
    assert len(blocks[1]["items"]) == 2


def test_truncated_json_with_bullet_content_never_leaks_key_names():
    raw = """[
      {"type": "summary", "content": "Here are the weather facts we could find."},
      {"type": "bullet", "content": "Current temp is 23C", "extra": """
    blocks = parse_structured_blocks(raw)
    rendered = blocks_to_markdown(blocks)
    assert "Here are the weather facts we could find." in rendered
    assert "\n- content" not in rendered
    assert "\n- bullet" not in rendered


def test_parse_blocks_unwraps_markdown_string_and_table():
    raw = (
        '{"blocks":["**Summary:**\\nThe notes mention a weekly meeting.\\n\\nKey Findings\\n'
        '- **Current practice:** Weekly cross-department sync.\\n'
        '- **Need:** A short daily check-in.\\n\\n'
        'Suggested Daily Meeting\\n'
        '| Element | What to do |\\n'
        '|---|---|\\n'
        '| Time | 10-15 minutes |\\n'
        '| Attendees | Sales and QA |"]}'
    )
    blocks = parse_structured_blocks(raw)
    assert blocks[0] == {"type": "summary", "text": "The notes mention a weekly meeting."}
    assert blocks[1]["type"] == "bullets"
    assert len(blocks[1]["items"]) == 2
    assert blocks[2]["type"] == "table"
    assert blocks[2]["title"] == "Suggested Daily Meeting"
    assert blocks[2]["columns"] == ["Element", "What to do"]
    assert blocks[2]["rows"] == [["Time", "10-15 minutes"], ["Attendees", "Sales and QA"]]
