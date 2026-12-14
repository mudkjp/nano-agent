import json
import os
import time
from pathlib import Path

from .config import RateLimitsConfig

USAGE_PATH = Path("usage.json")


class RateLimiter:
    def __init__(self, config: RateLimitsConfig, path: Path = USAGE_PATH) -> None:
        self.config = config
        self.path = path
        self.max_period = max(
            (limit.period for limit in config.global_ + config.user), default=0
        )

        self.usage: list[tuple[float, int, float]] = []

        if path.exists():
            self.usage = json.loads(path.read_text(encoding="utf-8"))

    def can_use(self, *, user_id: int) -> bool:
        now = time.time()

        for limits, target in (
            (self.config.global_, None),
            (self.config.user, user_id),
        ):
            for limit in limits:
                cutoff = now - limit.period
                total = sum(
                    cost
                    for timestamp, user, cost in self.usage
                    if timestamp > cutoff and (target is None or user == target)
                )

                if total >= limit.max_cost:
                    return False

        return True

    def log_usage(self, *, user_id: int, cost: float) -> None:
        if not self.max_period:
            return

        now = time.time()
        cutoff = now - self.max_period
        self.usage = [entry for entry in self.usage if entry[0] > cutoff]
        self.usage.append((now, user_id, cost))

        temporary_path = self.path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(self.usage, indent=4) + "\n", encoding="utf-8"
        )

        os.replace(temporary_path, self.path)
