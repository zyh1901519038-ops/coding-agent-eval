"""Runtime configuration loaded when Settings is instantiated."""

from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field, PositiveInt, SecretStr
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from mini_agent.schemas import SandboxPolicy

_API_KEY_NAMES = ("DEEPSEEK_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")


def _canonical_keys(source: PydanticBaseSettingsSource) -> dict[str, Any]:
    """Use one key per LLM field before pydantic-settings merges sources.

    In 2.3 each source emits the alias it matched. Different aliases can then
    survive the merge, letting a value from .env outrank the process environment.
    """
    values = source().copy()
    for names in (
        (*_API_KEY_NAMES, "api_key"),
        ("LLM_MODEL", "model"),
        ("LLM_BASE_URL", "base_url"),
        ("MINI_AGENT_DB_PATH", "DB_PATH", "db_path"),
    ):
        for name in names:
            if name in values:
                values[names[0]] = values.pop(name)
                break
    return values


class Settings(BaseSettings):
    """Read constructor overrides, process environment, then a UTF-8 .env file.

    Within each environment source the first nonempty key wins in the order
    DEEPSEEK_API_KEY, LLM_API_KEY, OPENAI_API_KEY. Missing keys allow offline use.
    LLM_BASE_URL and LLM_MODEL configure an OpenAI-compatible endpoint.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        populate_by_name=True,
        extra="ignore",
    )

    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices(*_API_KEY_NAMES),
    )
    base_url: str = Field(default="https://api.deepseek.com/v1", validation_alias="LLM_BASE_URL")
    model: str = Field(default="deepseek-chat", validation_alias="LLM_MODEL")
    db_path: Path = Field(
        default=Path("data/mini_agent.db"),
        validation_alias=AliasChoices("MINI_AGENT_DB_PATH", "DB_PATH"),
    )
    public_demo_mode: bool = False
    reports_dir: Path = Path("reports")
    sandbox_timeout_s: PositiveInt = 20
    sandbox_memory_limit_mb: PositiveInt = 512
    sandbox_allow_network: bool = False
    context_token_budget: PositiveInt = 6000
    max_turns: PositiveInt = 12

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Resolve aliases independently at each level before applying source precedence."""
        return tuple(
            InitSettingsSource(settings_cls, _canonical_keys(source))
            for source in (init_settings, env_settings, dotenv_settings, file_secret_settings)
        )

    @property
    def sandbox_policy(self) -> SandboxPolicy:
        """Translate application settings into the policy consumed by both backends."""
        return SandboxPolicy(
            timeout_s=self.sandbox_timeout_s,
            memory_limit_mb=self.sandbox_memory_limit_mb,
            allow_network=self.sandbox_allow_network,
        )
