import asyncio
from datetime import datetime
import json
import os
from pathlib import Path

import aiohttp
import discord
from dotenv import load_dotenv
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic_ai import Agent, ModelSettings, RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserContent,
    UserPromptPart,
)
from pydantic_ai.models import Model
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel
from pydantic_ai.models.openrouter import OpenRouterModel, OpenRouterModelSettings
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai_chatgpt import (
    OpenAIChatGPTCredentials,
    OpenAIChatGPTProvider,
)
from pydantic_ai.providers.openrouter import OpenRouterProvider

from .config import DEFAULT_PROMPT, Config, ModelCost, Provider
from .limiter import RateLimiter, Request, RequestContext
from .tools import DEFAULT_TIMEOUT, AgentDeps, bash, web_search

AUTH_PATH = Path.home() / ".config/chatgpt-subscription/auth.json"
TEMPLATES_PATH = Path("templates")
CONTEXT_TEMPLATE = "context.md.jinja"
MAX_HISTORIES = 500
INTENTS = discord.Intents.default()
INTENTS.members = True
INTENTS.message_content = True


def load_chatgpt_credentials(path: Path = AUTH_PATH) -> OpenAIChatGPTCredentials:
    data = json.loads(path.read_text(encoding="utf-8"))
    credentials = data["credentials"]
    scopes = data.get("scopes", [])

    return OpenAIChatGPTCredentials(
        client_id=data["clientId"],
        access_token=credentials["accessToken"],
        refresh_token=credentials["refreshToken"],
        id_token=data.get("idToken"),
        scope=" ".join(scopes) if isinstance(scopes, list) else str(scopes),
    )


def resolve_secret(value: str) -> str | None:
    if value.startswith("$"):
        return os.getenv(value[1:])

    return value.strip() or None


def build_model(
    provider: Provider, model: str, chatgpt_provider: OpenAIChatGPTProvider
) -> Model:
    match provider:
        case "openai":
            return OpenAIResponsesModel(model, provider=chatgpt_provider)

        case "openrouter":
            return OpenRouterModel(
                model,
                provider=OpenRouterProvider(),
                settings=OpenRouterModelSettings(
                    openrouter_provider={"sort": "price"},
                ),
            )

        case "google":
            return GoogleModel(model, provider=GoogleProvider())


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
    except discord.NotFound, discord.Forbidden, discord.HTTPException:
        return None


def resolve_member_name(message: discord.Message) -> str:
    author = message.author

    if isinstance(author, discord.Member):
        return author.nick or author.display_name

    if message.guild is not None:
        member = message.guild.get_member(author.id)

        if member is not None:
            return member.nick or member.display_name

    return author.display_name


async def build_user_parts(message: discord.Message) -> list[UserContent]:
    text = (message.clean_content or message.content or "").strip()
    images: list[BinaryContent] = []
    other_attachments: list[str] = []

    for attachment in message.attachments:
        media_type = (attachment.content_type or "").split(";", 1)[0].strip().lower()

        if media_type.startswith("image/"):
            try:
                data = await attachment.read()
                images.append(BinaryContent(data=data, media_type=media_type))
            except discord.HTTPException:
                other_attachments.append(f"[Attachment: {attachment.url}]")
        else:
            other_attachments.append(f"[Attachment: {attachment.url}]")

    if other_attachments:
        urls = "\n".join(other_attachments)
        text = f"{text}\n{urls}" if text else urls

    if not text and not images:
        text = "[empty message]"

    author_name = resolve_member_name(message)
    header = f"{author_name}: {text}" if text else f"{author_name}:"

    return [header, *images]


async def build_reply_context(
    message: discord.Message,
    bot_user_id: int,
    first_parent: discord.Message | None = None,
) -> tuple[list[ModelMessage], list[UserContent]]:
    chain: list[discord.Message] = [message]
    seen_ids = {message.id}
    parent = first_parent
    current = message

    while True:
        if parent is None:
            parent = await resolve_parent(current)

        if parent is None or parent.id in seen_ids:
            break

        chain.append(parent)
        seen_ids.add(parent.id)
        current = parent
        parent = None

    chain.reverse()
    turns: list[tuple[str, list[UserContent]]] = []

    for m in chain:
        if m.author.id == bot_user_id:
            role = "assistant"
            text = (m.clean_content or m.content or "").strip()
            parts: list[UserContent] = [text or "[empty message]"]
        else:
            role = "user"
            parts = await build_user_parts(m)

        if turns and turns[-1][0] == role:
            turns[-1][1].extend(parts)
        else:
            turns.append((role, parts))

    prompt = turns.pop()[1]

    if turns and turns[0][0] == "assistant":
        turns.insert(0, ("user", ["[earlier message unavailable]"]))

    history: list[ModelMessage] = []

    for role, parts in turns:
        if role == "assistant":
            content = "\n".join(part for part in parts if isinstance(part, str))
            history.append(ModelResponse(parts=[TextPart(content=content)]))
        else:
            history.append(ModelRequest(parts=[UserPromptPart(content=parts)]))

    return history, prompt


class DiscordBot(discord.Client):
    def __init__(
        self,
        name: str,
        agent: Agent[AgentDeps, str] | None,
        *,
        model_id: str | None,
        guild_id: int,
        owner_id: int,
        rate_limiter: RateLimiter,
        cost: ModelCost,
        session: aiohttp.ClientSession,
        prompt: str = "prompt.md.jinja",
    ) -> None:
        super().__init__(
            intents=INTENTS if agent is not None else discord.Intents.none()
        )

        self.name = name
        self.model_id = model_id
        self.agent = agent
        self.guild_id = guild_id
        self.owner_id = owner_id
        self.rate_limiter = rate_limiter
        self.cost = cost
        self.session = session
        self.static_instructions: str | None = None
        self.histories: dict[int, list[ModelMessage]] = {}

        environment = Environment(
            loader=FileSystemLoader(TEMPLATES_PATH),
            autoescape=select_autoescape(),
            trim_blocks=True,
            lstrip_blocks=True,
        )

        self.prompt = (
            environment.get_template(prompt)
            if (TEMPLATES_PATH / prompt).is_file()
            else environment.from_string(prompt)
        )

        self.context_prompt = environment.get_template(CONTEXT_TEMPLATE)

        if self.agent is not None:

            @self.agent.instructions(name="context", on_change="append")
            def channel_context(ctx: RunContext[AgentDeps]) -> str:
                now = datetime.now().astimezone()
                message = ctx.deps.message
                members = (
                    sorted(message.guild.members, key=lambda member: member.id)
                    if message.guild is not None
                    else []
                )

                return self.context_prompt.render(
                    message=message,
                    members=members,
                    today=now.strftime("%A, %B %d, %Y (%Z)"),
                )

    async def on_ready(self) -> None:
        if self.user is not None:
            self.static_instructions = self.prompt.render(
                name=self.name,
                model_id=self.model_id,
                user=self.user,
            )

        print(f"Started {self.name} bot.")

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

        is_mentioned = any(user.id == self.user.id for user in message.mentions)

        parent = (
            await resolve_parent(message) if message.reference is not None else None
        )

        is_reply = parent is not None and parent.author.id == self.user.id

        if not (is_mentioned or is_reply):
            return

        context = RequestContext(
            guild_id=message.guild.id,
            user_id=message.author.id,
        )

        if message.author.id != self.owner_id and not self.rate_limiter.can_use(
            context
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
                deps=AgentDeps(message=message, session=self.session),
                message_history=history,
                instructions=self.static_instructions,
            )

        usage = result.usage

        self.rate_limiter.log_usage(
            Request(
                cost=self.cost,
                context=context,
                input_tokens=usage.input_tokens,
                cached_input_tokens=usage.cache_read_tokens,
                output_tokens=usage.output_tokens,
            )
        )

        output = result.output.strip()

        if output:
            sent = await message.reply(output[:2000], mention_author=False)
            self.histories[sent.id] = result.all_messages()

            if len(self.histories) > MAX_HISTORIES:
                self.histories.pop(next(iter(self.histories)))


async def run_bot(bot: DiscordBot, token: str) -> None:
    async with bot:
        await bot.start(token)


async def main() -> None:
    guild_id = int(os.environ["GUILD_ID"])
    owner_id = int(os.environ["OWNER_ID"])

    chatgpt_provider = OpenAIChatGPTProvider(load_chatgpt_credentials())

    config = Config.load()
    rate_limiter = RateLimiter.from_config(config.rate_limits)
    timeout = aiohttp.ClientTimeout(total=DEFAULT_TIMEOUT)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        bots: list[tuple[DiscordBot, str]] = []

        for account in config.accounts:
            token = resolve_secret(account.discord_token)

            if not token:
                continue

            model = (
                build_model(account.provider, account.model, chatgpt_provider)
                if account.provider and account.model
                else None
            )

            model_settings = ModelSettings(
                cache=True,
                framing_announcement="always",
            )

            if account.reasoning_effort is not None:
                model_settings["thinking"] = account.reasoning_effort

            agent = (
                Agent(
                    model=model,
                    deps_type=AgentDeps,
                    model_settings=model_settings,
                    tools=[bash, web_search],
                )
                if model is not None
                else None
            )

            bots.append(
                (
                    DiscordBot(
                        account.name,
                        agent,
                        model_id=account.model,
                        guild_id=guild_id,
                        owner_id=owner_id,
                        rate_limiter=rate_limiter,
                        cost=account.cost,
                        session=session,
                        prompt=account.prompt or DEFAULT_PROMPT,
                    ),
                    token,
                )
            )

        await asyncio.gather(*(run_bot(bot, token) for bot, token in bots))


if __name__ == "__main__":
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
    load_dotenv()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
