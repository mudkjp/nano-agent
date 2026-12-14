import json
import os
import time
from pathlib import Path

from .config import RateLimitsConfig

USAGE_PATH = Path("usage.json")


class RateLimiter:
    def __init__(self, config: RateLimitsConfig, path: Path = USAGE_PATH) -> None:
        self.limits = {
            bucket: entries
            for bucket, entries in (("GUILD", config.guild), ("USER", config.user))
            if entries
        }

        self.path = path
        self.buckets: dict[tuple[str, int], list[tuple[float, float]]] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return

        data = json.loads(self.path.read_text(encoding="utf-8"))
        now = time.time()

        for bucket, entries_by_id in data.items():
            if bucket not in ("GUILD", "USER"):
                continue

            for entity_id, entries in entries_by_id.items():
                key = (bucket, int(entity_id))

                self.buckets[key] = [
                    (float(timestamp), float(cost)) for timestamp, cost in entries
                ]

                if bucket in self.limits:
                    self.prune(key, now)

    def save(self) -> None:
        data: dict[str, dict[str, list[tuple[float, float]]]] = {}

        for (bucket, entity_id), entries in self.buckets.items():
            if not entries:
                continue

            data.setdefault(bucket, {})[str(entity_id)] = entries

        temporary_path = self.path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(data, indent=4) + "\n", encoding="utf-8")
        os.replace(temporary_path, self.path)

    def prune(self, key: tuple[str, int], now: float) -> list[tuple[float, float]]:
        max_period = max(limit.period for limit in self.limits[key[0]])
        entries = [
            (timestamp, cost)
            for timestamp, cost in self.buckets.get(key, [])
            if now - timestamp < max_period
        ]

        self.buckets[key] = entries
        return entries

    def keys_for(self, guild_id: int, user_id: int) -> list[tuple[str, int]]:
        return [
            (bucket, entity_id)
            for bucket, entity_id in (("GUILD", guild_id), ("USER", user_id))
            if bucket in self.limits
        ]

    def can_use(self, guild_id: int, user_id: int) -> bool:
        now = time.time()

        for key in self.keys_for(guild_id, user_id):
            entries = self.prune(key, now)

            for limit in self.limits[key[0]]:
                current_total_cost = sum(
                    cost
                    for timestamp, cost in entries
                    if now - timestamp < limit.period
                )

                if current_total_cost >= limit.max_cost:
                    return False

        return True

    def log_usage(self, guild_id: int, user_id: int, cost: float) -> None:
        now = time.time()

        for key in self.keys_for(guild_id, user_id):
            self.prune(key, now).append((now, cost))

        self.save()
