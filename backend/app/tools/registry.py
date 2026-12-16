import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[Any]]
    allowed_domains: tuple[str, ...] = ("all",)
    timeout_seconds: float = 20.0


class ToolRegistry:
    """Central typed tool registry enforcing schema validation, domain permissions, and timeouts."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "allowed_domains": list(t.allowed_domains),
                "schema": t.args_schema.model_json_schema(),
            }
            for t in self._tools.values()
        ]

    async def execute(self, name: str, raw_args: dict[str, Any], domain: str = "all") -> Any:
        spec = self._tools.get(name)
        if spec is None:
            raise ValueError(f"Unknown tool: {name}")
        if "all" not in spec.allowed_domains and domain not in spec.allowed_domains and domain != "all":
            raise PermissionError(f"Tool '{name}' is not permitted for domain '{domain}'.")

        validated = spec.args_schema(**raw_args)
        logger.info(
            "Executing tool",
            extra={"extra_data": {"event": "tool_exec", "tool": name, "domain": domain}},
        )
        return await asyncio.wait_for(spec.handler(validated), timeout=spec.timeout_seconds)
