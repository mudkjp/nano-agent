import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai.settings import ThinkingLevel

CONFIG_PATH = Path("config.json")
SCHEMA_PATH = Path("config.schema.json")
DEFAULT_PROMPT = "prompt.md.jinja"

type Provider = Literal["openai-compatible", "openrouter", "google"]


class ModelCost(BaseModel, extra="forbid"):
    input: float = 0.0
    cached_input: float | None = None
    output: float = 0.0


class RateLimit(BaseModel, extra="forbid"):
    max_cost: float
    period: float


class RateLimitsConfig(BaseModel, extra="forbid"):
    guild: list[RateLimit] = Field(default_factory=list)
    user: list[RateLimit] = Field(default_factory=list)


class ModelConfig(BaseModel, extra="forbid"):
    prompt: str | None = None
    reasoning_effort: ThinkingLevel | None = None


class AccountConfig(ModelConfig, extra="forbid"):
    name: str
    discord_token: str
    provider: Provider | None = None
    model: str | None = None
    cost: ModelCost = Field(default_factory=ModelCost)


class Config(ModelConfig, extra="forbid"):
    rate_limits: RateLimitsConfig = Field(default_factory=RateLimitsConfig)
    accounts: list[AccountConfig]

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> Config:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def model_post_init(self, context: object) -> None:
        for account in self.accounts:
            for field in ModelConfig.model_fields:
                if field not in account.model_fields_set:
                    setattr(account, field, getattr(self, field))


if __name__ == "__main__":
    schema = json.dumps(Config.model_json_schema(), indent=4)
    SCHEMA_PATH.write_text(f"{schema}\n", encoding="utf-8")
