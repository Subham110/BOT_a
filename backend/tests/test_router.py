from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agents.supervisor import classify_request


@pytest.mark.asyncio
async def test_router_classifies_legal_with_mocked_groq():
    mock_resp = MagicMock()
    mock_resp.content = (
        '{"primary_route": "legal", "specialists": ["legal"], '
        '"needs_web_search": false, "is_complex_deep_task": false, '
        '"needs_comparison": false, "reasoning": "NDA breach question"}'
    )
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_resp)

    with patch("app.agents.supervisor.get_groq_llm", return_value=mock_llm):
        decision = await classify_request("Spot indemnity issues in the NDA breach case.", project_domain="legal")

    assert decision.primary_route == "legal"
    assert decision.specialists == ["legal"]
    assert decision.needs_web_search is False


@pytest.mark.asyncio
async def test_router_classifies_banking_and_search():
    mock_resp = MagicMock()
    mock_resp.content = (
        '```json\n{"primary_route": "banking", "specialists": ["banking", "search"], '
        '"needs_web_search": true, "is_complex_deep_task": false, '
        '"needs_comparison": true, "reasoning": "Compare LTV with latest rules"}\n```'
    )
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_resp)

    with patch("app.agents.supervisor.get_groq_llm", return_value=mock_llm):
        decision = await classify_request("Compare our loan LTV policy with latest RBI norms.", project_domain="banking")

    assert decision.primary_route == "banking"
    assert decision.specialists == ["banking", "search"]
    assert decision.needs_web_search is True
    assert decision.needs_comparison is True


@pytest.mark.asyncio
async def test_router_falls_back_to_heuristic_on_llm_error():
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=RuntimeError("Groq timeout"))

    with patch("app.agents.supervisor.get_groq_llm", return_value=mock_llm):
        decision = await classify_request(
            "Conduct a full audit and comprehensive report on Q4 balance sheet ratios and revenue.",
            project_domain="finance",
        )

    assert decision.primary_route == "deep"
    assert decision.is_complex_deep_task is True
    assert "finance" in decision.specialists


@pytest.mark.asyncio
async def test_router_routes_general_coding_query_without_kb_or_legal_fallback():
    mock_resp = MagicMock()
    mock_resp.content = (
        '{"primary_route": "general", "specialists": ["general"], '
        '"needs_web_search": false, "requires_kb_or_web": false, '
        '"is_complex_deep_task": false, "needs_comparison": false, '
        '"reasoning": "General Python coding question"}'
    )
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(return_value=mock_resp)

    with patch("app.agents.supervisor.get_groq_llm", return_value=mock_llm):
        decision = await classify_request("Write a Python function to merge two sorted lists.")

    assert decision.primary_route == "general"
    assert decision.specialists == ["general"]
    assert decision.requires_kb_or_web is False


@pytest.mark.asyncio
async def test_heuristic_defaults_unknown_queries_to_general():
    mock_llm = MagicMock()
    mock_llm.ainvoke = AsyncMock(side_effect=RuntimeError("Groq unavailable"))

    with patch("app.agents.supervisor.get_groq_llm", return_value=mock_llm):
        decision = await classify_request("Explain how photosynthesis works in simple terms.")

    assert decision.primary_route == "general"
    assert decision.specialists == ["general"]
    assert decision.requires_kb_or_web is False
