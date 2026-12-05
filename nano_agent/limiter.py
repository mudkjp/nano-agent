import json
import os
import time
from enum import Enum, auto
from pathlib import Path
from typing import NamedTuple

from .config import ModelCost, RateLimitsConfig

USAGE_PATH = Path("usage.json")


class Bucket(Enum):
    GUILD = auto()
    USER = auto()


class RequestContext(NamedTuple):
    guild_id: int
    user_id: int


class Request(NamedTuple):
    cost: ModelCost
    context: RequestContext
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int


class RateLimiter:
    def __init__(
        self,
        limits: dict[Bucket, list[tuple[float, float]]],
        path: Path = USAGE_PATH,
    ) -> None:
        self.limits = {bucket: entries for bucket, entries in limits.items() if entries}
        self.path = path
        self.buckets: dict[tuple[Bucket, int], list[tuple[float, float]]] = {}
        self.load()

    @classmethod
    def from_config(
        cls, config: RateLimitsConfig, path: Path = USAGE_PATH
    ) -> RateLimiter:
        limits: dict[Bucket, list[tuple[float, float]]] = {}

        if config.guild:
            limits[Bucket.GUILD] = [
                (limit.max_cost, limit.period) for limit in config.guild
            ]

        if config.user:
            limits[Bucket.USER] = [
                (limit.max_cost, limit.period) for limit in config.user
            ]

        return cls(limits, path=path)

    def load(self) -> None:
        if not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        now = time.time()

        for bucket_name, entries_by_id in data.items():
            if bucket_name not in Bucket.__members__:
                continue

            bucket = Bucket[bucket_name]

            for entity_id, entries in entries_by_id.items():
                key = (bucket, int(entity_id))
                self.buckets[key] = [
                    (float(timestamp), float(cost)) for timestamp, cost in entries
                ]

                if bucket in self.limits:
                    max_period = max(period for _, period in self.limits[bucket])
                    self.prune(key, max_period, now)

    def save(self) -> None:
        data: dict[str, dict[str, list[list[float]]]] = {}

        for (bucket, entity_id), entries in self.buckets.items():
            if not entries:
                continue

            bucket_data = data.setdefault(bucket.name, {})
            bucket_data[str(entity_id)] = [
                [timestamp, cost] for timestamp, cost in entries
            ]

        temp_path = self.path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
        os.replace(temp_path, self.path)

    def get_cost(
        self,
        *,
        cost: ModelCost,
        input_tokens: int,
        cached_input_tokens: int,
        output_tokens: int,
    ) -> float:
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
        cached_input_cost = (
            cost.cached_input if cost.cached_input is not None else cost.input
        )

        return (
            (uncached_input_tokens * cost.input)
            + (cached_input_tokens * cached_input_cost)
            + (output_tokens * cost.output)
        ) / 1_000_000

    def prune(self, key: tuple[Bucket, int], period: float, now: float) -> None:
        if key in self.buckets:
            self.buckets[key] = [
                (timestamp, cost)
                for timestamp, cost in self.buckets[key]
                if now - timestamp < period
            ]
        else:
            self.buckets[key] = []

    def keys_for(self, context: RequestContext) -> list[tuple[Bucket, int]]:
        keys: list[tuple[Bucket, int]] = []

        if Bucket.GUILD in self.limits:
            keys.append((Bucket.GUILD, context.guild_id))

        if Bucket.USER in self.limits:
            keys.append((Bucket.USER, context.user_id))

        return keys

    def can_use(self, context: RequestContext, /) -> bool:
        now = time.time()

        for key in self.keys_for(context):
            limits = self.limits[key[0]]
            max_period = max(period for _, period in limits)
            self.prune(key, max_period, now)

            for max_cost, period in limits:
                current_total_cost = sum(
                    cost
                    for timestamp, cost in self.buckets[key]
                    if now - timestamp < period
                )

                if current_total_cost >= max_cost:
                    return False

        return True

    def log_usage(self, request: Request, /) -> None:
        cost = self.get_cost(
            cost=request.cost,
            input_tokens=request.input_tokens,
            cached_input_tokens=request.cached_input_tokens,
            output_tokens=request.output_tokens,
        )

        now = time.time()

        for key in self.keys_for(request.context):
            max_period = max(period for _, period in self.limits[key[0]])
            self.prune(key, max_period, now)
            self.buckets[key].append((now, cost))

        self.save()
