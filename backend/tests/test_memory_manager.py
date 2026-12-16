from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.memory.manager import MemoryManager
from app.memory.pii_scrubber import scrub_memory_candidate
from app.schemas.memory import MemoryRecord


def test_pii_scrubber_blocks_and_masks_sensitive_ids():
    # Pure SSN only -> rejected completely (None)
    safe, had_pii = scrub_memory_candidate("123-45-6789")
    assert had_pii is True
    assert safe is None

    # Mixed sentence with Aadhaar + Luhn-valid Visa test card + account number -> scrubbed cleanly
    mixed = "Client discussed loan terms; SSN 123-45-6789, card 4111-1111-1111-1111, account number: 9876543210."
    cleaned, flagged = scrub_memory_candidate(mixed)
    assert flagged is True
    assert cleaned is not None
    assert "123-45-6789" not in cleaned
    assert "4111-1111-1111-1111" not in cleaned
    assert "9876543210" not in cleaned
    assert "[REDACTED_GOV_ID]" in cleaned
    assert "[REDACTED_CARD_****1111]" in cleaned
    assert "[REDACTED_ACCOUNT]" in cleaned


@pytest.mark.asyncio
async def test_memory_manager_deduplicates_and_merges():
    now = datetime.now(timezone.utc)
    existing = MemoryRecord(
        id="mem-1",
        user_id="default",
        project_id="proj-1",
        memory_type="procedural",
        content="User prefers bullet summaries.",
        confidence=0.8,
        source_chat_id="chat-1",
        created_at=now,
        updated_at=now,
        score=0.92,
    )

    mock_qdrant = AsyncMock()
    manager = MemoryManager(qdrant=mock_qdrant, cache=None)

    with (
        patch("app.memory.manager.search_memories", new=AsyncMock(return_value=[existing])),
        patch.object(manager, "_merge_texts", new=AsyncMock(return_value="User prefers executive bullet summaries with citations.")),
        patch("app.memory.manager.upsert_memory", new=AsyncMock(return_value=existing)) as mock_upsert,
    ):
        saved, was_merge = await manager.save_or_merge_candidate(
            user_id="default",
            project_id="proj-1",
            source_chat_id="chat-2",
            memory_type="procedural",
            content="User wants citations in bullet summaries.",
            confidence=0.85,
        )

    assert saved is not None
    assert was_merge is True
    mock_upsert.assert_awaited_once()
    kwargs = mock_upsert.call_args.kwargs
    assert kwargs["memory_id"] == "mem-1"
    assert kwargs["project_id"] == "proj-1"
    assert kwargs["confidence"] == 0.9


@pytest.mark.asyncio
async def test_memory_manager_rejects_pure_pii_before_storage():
    mock_qdrant = AsyncMock()
    manager = MemoryManager(qdrant=mock_qdrant, cache=None)

    with patch("app.memory.manager.upsert_memory", new=AsyncMock()) as mock_upsert:
        saved, was_merge = await manager.save_or_merge_candidate(
            user_id="default",
            project_id="proj-1",
            source_chat_id="chat-1",
            memory_type="semantic",
            content="SSN: 123-45-6789",
            confidence=0.9,
        )

    assert saved is None
    assert was_merge is False
    mock_upsert.assert_not_awaited()
