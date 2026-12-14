import asyncio
import os
from collections.abc import Callable
from datetime import datetime
from itertools import groupby
from pathlib import Path

import aiohttp
import discord
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic_ai import (
    Agent,
    BinaryContent,
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RunContext,
    TextPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models.openrouter import OpenRouterModelSettings

from .config import AccountConfig, Config
from .limiter import RateLimiter
from .tools import DEFAULT_TIMEOUT, AgentDeps, bash, web_search

TEMPLATES_PATH = Path("templates")
MAX_HISTORIES = 500

INTENTS = discord.Intents.default()
INTENTS.members = True
INTENTS.message_content = True

ENVIRONMENT = Environment(
    loader=FileSystemLoader(TEMPLATES_PATH),
    autoescape=select_autoescape(),
    trim_blocks=True,
    lstrip_blocks=True,
)

PROMPT = ENVIRONMENT.get_template("prompt.md.jinja")


def render_block(name: str, /, **variables: object) -> str:
    return "".join(PROMPT.blocks[name](PROMPT.new_context(variables))).strip()


def create_instruction(
    name: str,
) -> Callable[[RunContext[AgentDeps]], InstructionPart]:
    def render(context: RunContext[AgentDeps]) -> InstructionPart:
        today = datetime.now().astimezone().strftime("%A, %B %d, %Y (%Z)")
        content = render_block(name, message=context.deps.message, today=today)
        return InstructionPart(content, name=name, on_change="append")

    return render


def build_agent(account: AccountConfig) -> Agent[AgentDeps, str] | None:
    if not (account.provider and account.model):
        return None

    if account.provider == "openai-compatible" and not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required.")

    provider = "openai" if account.provider == "openai-compatible" else account.provider

    model_settings: OpenRouterModelSettings = {
        "cache": True,
        "framing_announcement": "always",
    }

    if account.provider == "openrouter":
        model_settings["openrouter_provider"] = {"sort": "price"}

    if account.reasoning_effort is not None:
        model_settings["thinking"] = account.reasoning_effort

    return Agent(
        f"{provider}:{account.model}",
        deps_type=AgentDeps,
        model_settings=model_settings,
        instructions=[
            create_instruction(name) for name in PROMPT.blocks if name != "system"
        ],
        tools=[bash, web_search],
    )


async def resolve_parent(message: discord.Message) -> discord.Message | None:
    reference = message.reference

    if reference is None or reference.message_id is None:
        return None

    if isinstance(reference.resolved, discord.Message):
        return reference.resolved

    if isinstance(reference.resolved, discord.DeletedReferencedMessage):
        return None

    try:
        return await message.channel.fetch_message(reference.message_id)
    except discord.HTTPException:
        return None


async def build_user_parts(message: discord.Message) -> list[UserContent]:
    raw_text = (message.clean_content or message.content or "").strip()
    lines = [raw_text] if raw_text else []
    images: list[BinaryContent] = []

    for attachment in message.attachments:
        media_type = (attachment.content_type or "").split(";", 1)[0].strip().lower()

        if media_type.startswith("image/"):
            try:
                data = await attachment.read()
                images.append(BinaryContent(data=data, media_type=media_type))
                continue
            except discord.HTTPException:
                pass

        lines.append(f"[Attachment: {attachment.url}]")

    text = "\n".join(lines) or ("" if images else "[empty message]")
    author = message.author

    if not isinstance(author, discord.Member) and message.guild is not None:
        author = message.guild.get_member(author.id) or author

    return [f"{author.display_name}: {text}".rstrip(), *images]


async def build_reply_context(
    message: discord.Message,
    bot_user_id: int,
    first_parent: discord.Message | None = None,
) -> tuple[list[ModelMessage], list[UserContent]]:
    chain: list[discord.Message] = [message]
    seen_ids = {message.id}
    parent = first_parent

    while parent := parent or await resolve_parent(chain[-1]):
        if parent.id in seen_ids:
            break

        chain.append(parent)
        seen_ids.add(parent.id)
        parent = None

    grouped = groupby(reversed(chain), key=lambda m: m.author.id == bot_user_id)
    groups = [(is_bot, list(group)) for is_bot, group in grouped]
    prompt = [part for m in groups.pop()[1] for part in await build_user_parts(m)]
    history: list[ModelMessage] = []

    for is_bot, group in groups:
        if is_bot:
            if not history:
                history.append(
                    ModelRequest.user_text_prompt("[earlier message unavailable]")
                )

            content = "\n".join(
                (m.clean_content or m.content or "").strip() or "[empty message]"
                for m in group
            )

            history.append(ModelResponse(parts=[TextPart(content=content)]))
        else:
            parts = [part for m in group for part in await build_user_parts(m)]
            history.append(ModelRequest(parts=[UserPromptPart(content=parts)]))

    return history, prompt


class DiscordBot(discord.Client):
    def __init__(
        self,
        account: AccountConfig,
        *,
        guild_id: int,
        owner_id: int,
        rate_limiter: RateLimiter,
        session: aiohttp.ClientSession,
    ) -> None:
        self.account = account
        self.agent = build_agent(account)

        super().__init__(
            intents=INTENTS if self.agent is not None else discord.Intents.none()
        )

        self.guild_id = guild_id
        self.owner_id = owner_id
        self.rate_limiter = rate_limiter
        self.session = session
        self.static_instructions: str | None = None
        self.histories: dict[int, list[ModelMessage]] = {}

    async def on_ready(self) -> None:
        if self.user is not None:
            self.static_instructions = render_block(
                "system",
                name=self.account.name,
                model_id=self.account.model,
                user=self.user,
            )

        print(f"Started {self.account.name} bot.")

    async def on_message(self, message: discord.Message) -> None:
        if (
            self.agent is None
            or self.user is None
            or message.author.id == self.user.id
            or message.author.bot
        ):
            return

        if message.guild is None or message.guild.id != self.guild_id:
            return

        parent = await resolve_parent(message)
        is_mentioned = self.user in message.mentions
        is_reply = parent is not None and parent.author.id == self.user.id

        if not (is_mentioned or is_reply):
            return

        if message.author.id != self.owner_id and not self.rate_limiter.can_use(
            message.guild.id, message.author.id
        ):
            await message.reply(
                "You have reached your usage limit. Please try again later.",
                mention_author=False,
            )
            return

        if parent is not None and parent.id in self.histories:
            history = self.histories[parent.id]
            prompt = await build_user_parts(message)
        else:
            history, prompt = await build_reply_context(
                message, self.user.id, first_parent=parent
            )

        async with message.channel.typing():
            result = await self.agent.run(
                prompt,
                deps=AgentDeps(message=message, http_session=self.session),
                message_history=history,
                instructions=self.static_instructions,
            )

        self.rate_limiter.log_usage(
            message.guild.id,
            message.author.id,
            self.account.cost.calculate(result.usage),
        )

        output = result.output.strip()

        if output:
            sent = await message.reply(output[:2000], mention_author=False)
            self.histories[sent.id] = result.all_messages()

            if len(self.histories) > MAX_HISTORIES:
                self.histories.pop(next(iter(self.histories)))


async def run_bot(bot: DiscordBot) -> None:
    async with bot:
        await bot.start(bot.account.discord_token)


async def main() -> None:
    config = Config.load()
    rate_limiter = RateLimiter(config.rate_limits)
    timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        bots = [
            DiscordBot(
                account,
                guild_id=config.guild_id,
                owner_id=config.owner_id,
                rate_limiter=rate_limiter,
                session=session,
            )
            for account in config.accounts
            if account.discord_token
        ]

        await asyncio.gather(*(run_bot(bot) for bot in bots))


if __name__ == "__main__":
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
    load_dotenv()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
