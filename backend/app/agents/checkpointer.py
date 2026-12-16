import base64
import json
import random
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from redis.asyncio import Redis


def _encode_typed(typed: tuple[str, bytes]) -> list[str]:
    t, data = typed
    return [t, base64.b64encode(data).decode("ascii")]


def _decode_typed(encoded: list[str]) -> tuple[str, bytes]:
    return encoded[0], base64.b64decode(encoded[1].encode("ascii"))


class AsyncPlainRedisSaver(BaseCheckpointSaver[str]):
    """LangGraph async checkpointer using standard Redis hashes/sets (no RediSearch required)."""

    def __init__(self, redis: Redis, ttl_seconds: int = 604800) -> None:
        super().__init__()
        self.redis = redis
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def _ns_key(thread_id: str) -> str:
        return f"lg:ns:{thread_id}"

    @staticmethod
    def _cp_key(thread_id: str, checkpoint_ns: str) -> str:
        return f"lg:cp:{thread_id}:{checkpoint_ns}"

    @staticmethod
    def _order_key(thread_id: str, checkpoint_ns: str) -> str:
        return f"lg:order:{thread_id}:{checkpoint_ns}"

    @staticmethod
    def _blob_key(thread_id: str, checkpoint_ns: str) -> str:
        return f"lg:blobs:{thread_id}:{checkpoint_ns}"

    @staticmethod
    def _writes_key(thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"lg:writes:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(str(current).split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016f}"

    async def _load_blobs(
        self, thread_id: str, checkpoint_ns: str, versions: ChannelVersions
    ) -> dict[str, Any]:
        if not versions:
            return {}
        blob_key = self._blob_key(thread_id, checkpoint_ns)
        fields = [f"{k}:{v}" for k, v in versions.items()]
        raw_vals = await self.redis.hmget(blob_key, fields)
        out: dict[str, Any] = {}
        for (channel, _), raw in zip(versions.items(), raw_vals):
            if raw is None:
                continue
            encoded = json.loads(raw)
            if encoded[0] == "empty":
                continue
            out[channel] = self.serde.loads_typed(_decode_typed(encoded))
        return out

    async def _load_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        writes_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)
        all_writes = await self.redis.hgetall(writes_key)
        if not all_writes:
            return []
        parsed = [json.loads(v) for v in all_writes.values()]
        parsed.sort(key=lambda item: (item["task_id"], item["idx"]))
        return [
            (item["task_id"], item["channel"], self.serde.loads_typed(_decode_typed(item["value"])))
            for item in parsed
        ]

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        if not checkpoint_id:
            latest = await self.redis.lindex(self._order_key(thread_id, checkpoint_ns), -1)
            if not latest:
                return None
            checkpoint_id = latest

        raw_cp = await self.redis.hget(self._cp_key(thread_id, checkpoint_ns), checkpoint_id)
        if not raw_cp:
            return None

        saved = json.loads(raw_cp)
        checkpoint_: Checkpoint = self.serde.loads_typed(_decode_typed(saved["checkpoint"]))
        metadata: CheckpointMetadata = self.serde.loads_typed(_decode_typed(saved["metadata"]))
        parent_id: str | None = saved.get("parent_id")

        channel_values = await self._load_blobs(
            thread_id, checkpoint_ns, checkpoint_.get("channel_versions", {})
        )
        pending_writes = await self._load_writes(thread_id, checkpoint_ns, checkpoint_id)

        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint={**checkpoint_, "channel_values": channel_values},
            metadata=metadata,
            pending_writes=pending_writes,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            ),
        )

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            return

        thread_id: str = config["configurable"]["thread_id"]
        cfg_ns = config["configurable"].get("checkpoint_ns")
        cfg_cp_id = get_checkpoint_id(config)
        before_cp_id = get_checkpoint_id(before) if before else None

        namespaces = [cfg_ns] if cfg_ns is not None else list(await self.redis.smembers(self._ns_key(thread_id)))
        remaining = limit

        for ns in namespaces:
            ids = await self.redis.lrange(self._order_key(thread_id, ns), 0, -1)
            for cp_id in reversed(ids):
                if cfg_cp_id and cp_id != cfg_cp_id:
                    continue
                if before_cp_id and cp_id >= before_cp_id:
                    continue
                if remaining is not None and remaining <= 0:
                    return

                raw_cp = await self.redis.hget(self._cp_key(thread_id, ns), cp_id)
                if not raw_cp:
                    continue
                saved = json.loads(raw_cp)
                metadata: CheckpointMetadata = self.serde.loads_typed(_decode_typed(saved["metadata"]))
                if filter and not all(metadata.get(k) == v for k, v in filter.items()):
                    continue

                if remaining is not None:
                    remaining -= 1

                checkpoint_: Checkpoint = self.serde.loads_typed(_decode_typed(saved["checkpoint"]))
                channel_values = await self._load_blobs(thread_id, ns, checkpoint_.get("channel_versions", {}))
                pending_writes = await self._load_writes(thread_id, ns, cp_id)
                parent_id = saved.get("parent_id")

                yield CheckpointTuple(
                    config={"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": cp_id}},
                    checkpoint={**checkpoint_, "channel_values": channel_values},
                    metadata=metadata,
                    pending_writes=pending_writes,
                    parent_config=(
                        {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
                        if parent_id
                        else None
                    ),
                )

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cp = checkpoint.copy()
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        values: dict[str, Any] = cp.pop("channel_values")  # type: ignore[misc]

        blob_updates: dict[str, str] = {}
        for k, v in new_versions.items():
            typed = self.serde.dumps_typed(values[k]) if k in values else ("empty", b"")
            blob_updates[f"{k}:{v}"] = json.dumps(_encode_typed(typed))

        if blob_updates:
            blob_key = self._blob_key(thread_id, checkpoint_ns)
            await self.redis.hset(blob_key, mapping=blob_updates)
            await self.redis.expire(blob_key, self.ttl_seconds)

        cp_payload = json.dumps(
            {
                "checkpoint": _encode_typed(self.serde.dumps_typed(cp)),
                "metadata": _encode_typed(self.serde.dumps_typed(metadata)),
                "parent_id": config["configurable"].get("checkpoint_id"),
            }
        )
        cp_key = self._cp_key(thread_id, checkpoint_ns)
        order_key = self._order_key(thread_id, checkpoint_ns)
        ns_key = self._ns_key(thread_id)

        await self.redis.hset(cp_key, cp["id"], cp_payload)
        await self.redis.rpush(order_key, cp["id"])
        await self.redis.sadd(ns_key, checkpoint_ns)

        for key in (cp_key, order_key, ns_key):
            await self.redis.expire(key, self.ttl_seconds)

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": cp["id"],
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id: str = config["configurable"]["checkpoint_id"]
        writes_key = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)

        existing = set(await self.redis.hkeys(writes_key))
        updates: dict[str, str] = {}
        for idx, (channel, val) in enumerate(writes):
            mapped_idx = WRITES_IDX_MAP.get(channel, idx)
            field = f"{task_id}:{mapped_idx}"
            if mapped_idx >= 0 and field in existing:
                continue
            updates[field] = json.dumps(
                {
                    "task_id": task_id,
                    "channel": channel,
                    "value": _encode_typed(self.serde.dumps_typed(val)),
                    "task_path": task_path,
                    "idx": mapped_idx,
                }
            )
        if updates:
            await self.redis.hset(writes_key, mapping=updates)
            await self.redis.expire(writes_key, self.ttl_seconds)

    async def adelete_thread(self, thread_id: str) -> None:
        ns_key = self._ns_key(thread_id)
        namespaces = await self.redis.smembers(ns_key)
        for ns in namespaces:
            ids = await self.redis.lrange(self._order_key(thread_id, ns), 0, -1)
            for cp_id in ids:
                await self.redis.delete(self._writes_key(thread_id, ns, cp_id))
            await self.redis.delete(
                self._cp_key(thread_id, ns),
                self._order_key(thread_id, ns),
                self._blob_key(thread_id, ns),
            )
        await self.redis.delete(ns_key)
