import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import RunUsage
from pydantic_ai.settings import ThinkingLevel

type Provider = Literal["openai-compatible", "openrouter", "google"]


def resolve_secret(value: str) -> str:
    if value.startswith("$"):
        return (os.getenv(value[1:]) or "").strip()

    return value.strip()


class ModelCost(BaseModel, extra="forbid"):
    input: float = 0.0
    cached_input: float | None = None
    output: float = 0.0

    def calculate(self, usage: RunUsage) -> float:
        cached_rate = self.input if self.cached_input is None else self.cached_input
        uncached_tokens = max(0, usage.input_tokens - usage.cache_read_tokens)

        return (
            uncached_tokens * self.input
            + usage.cache_read_tokens * cached_rate
            + usage.output_tokens * self.output
        ) / 1_000_000


class RateLimit(BaseModel, extra="forbid"):
    max_cost: float
    period: float


class RateLimitsConfig(BaseModel, extra="forbid"):
    guild: list[RateLimit] = Field(default_factory=list)
    user: list[RateLimit] = Field(default_factory=list)


class ModelConfig(BaseModel, extra="forbid"):
    reasoning_effort: ThinkingLevel | None = None


class AccountConfig(ModelConfig, extra="forbid"):
    name: str
    discord_token: str
    provider: Provider | None = None
    model: str | None = None
    cost: ModelCost = Field(default_factory=ModelCost)


class Config(ModelConfig, extra="forbid"):
    guild_id: int
    owner_id: int
    rate_limits: RateLimitsConfig = Field(default_factory=RateLimitsConfig)
    accounts: list[AccountConfig]

    @classmethod
    def load(cls, path: Path = Path("config.json")) -> Config:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def model_post_init(self, context: object) -> None:
        for account in self.accounts:
            account.discord_token = resolve_secret(account.discord_token)

            for field in ModelConfig.model_fields:
                if field not in account.model_fields_set:
                    setattr(account, field, getattr(self, field))


if __name__ == "__main__":
    schema = json.dumps(Config.model_json_schema(), indent=4)
    Path("config.schema.json").write_text(f"{schema}\n", encoding="utf-8")
