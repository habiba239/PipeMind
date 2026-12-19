
from dataclasses import dataclass
from pathlib import Path
import os

import sys

from dotenv import dotenv_values, find_dotenv, load_dotenv


@dataclass(frozen=True)
class AgentLLMConfig:
    provider: str | None
    model: str | None


@dataclass(frozen=True)
class ProviderConfig:
    api_key: str | None
    base_url: str | None


@dataclass(frozen=True)
class FallbackLLMConfig:
    provider: str | None
    model: str | None
    api_key: str | None
    base_url: str | None


@dataclass(frozen=True)
class E2BConfig:
    api_key: str | None
    template_id: str | None


@dataclass(frozen=True)
class LangfuseConfig:
    public_key: str | None
    secret_key: str | None
    host: str | None


@dataclass(frozen=True)
class Settings:
    assessment_llm: AgentLLMConfig
    planning_llm: AgentLLMConfig
    execution_llm: AgentLLMConfig
    critic_llm: AgentLLMConfig
    reporting_llm: AgentLLMConfig
    coding_llm: AgentLLMConfig
    optimization_llm: AgentLLMConfig

    fallback_llm: FallbackLLMConfig
    e2b: E2BConfig
    langfuse: LangfuseConfig

    max_revisions: int
    random_state: int
    # Global cap on extra trainings per Experiment in one optimization round.
    optimization_max_trainings: int
    # Max repair attempts the Execution Agent may spend per model.
    coding_max_repairs: int

    output_dir: Path
    tracking_dir: Path

    @classmethod
    def from_env(cls) -> "Settings":
        shell_before = {k: os.environ.get(k) for k in ("E2B_TEMPLATE_ID", "E2B_API_KEY")}
        env_file = find_dotenv(usecwd=True)
        load_dotenv()
        for key, shell_value in shell_before.items():
            file_value = (dotenv_values(env_file).get(key) if env_file else None)
            if shell_value and file_value and shell_value != file_value:
                shown = (lambda v: v) if key == "E2B_TEMPLATE_ID" else (lambda v: "<hidden>")
                print(f"WARNING: {key} is set in your shell ({shown(shell_value)}) and differs from {env_file} "
                      f"({shown(file_value)}). The SHELL value is used (python-dotenv does not override it). "
                      f"Run `unset {key}` or fix the shell/.env so the intended E2B template is used.", file=sys.stderr)

        def get_value(name: str) -> str | None:
            value = os.getenv(name, "").strip()
            return value or None

        def get_int(name: str, default: int) -> int:
            value = os.getenv(name, str(default))
            try:
                return int(value)
            except ValueError as exc:
                raise ValueError(
                    f"{name} must be an integer."
                ) from exc

        def get_agent_config(name: str) -> AgentLLMConfig:
            return AgentLLMConfig(
                provider=get_value(f"{name}_LLM_PROVIDER"),
                model=get_value(f"{name}_LLM_MODEL"),
            )

        max_revisions = get_int("MAX_REVISIONS", 1)
        if max_revisions < 0:
            raise ValueError("MAX_REVISIONS cannot be negative.")

        optimization_max_trainings = get_int("OPTIMIZATION_MAX_TRAININGS", 3)
        if optimization_max_trainings < 0:
            raise ValueError("OPTIMIZATION_MAX_TRAININGS cannot be negative.")
        coding_max_repairs = get_int("CODING_MAX_REPAIRS", 2)
        if coding_max_repairs < 0:
            raise ValueError("CODING_MAX_REPAIRS cannot be negative.")

        return cls(
            assessment_llm=get_agent_config("ASSESSMENT"),
            planning_llm=get_agent_config("PLANNING"),
            execution_llm=get_agent_config("EXECUTION"),
            critic_llm=get_agent_config("CRITIC"),
            reporting_llm=get_agent_config("REPORTING"),
            coding_llm=get_agent_config("CODING"),
            optimization_llm=get_agent_config("OPTIMIZATION"),

            fallback_llm=FallbackLLMConfig(
                provider=get_value("FALLBACK_LLM_PROVIDER"),
                model=get_value("FALLBACK_LLM_MODEL"),
                api_key=get_value("FALLBACK_LLM_API_KEY"),
                base_url=get_value("FALLBACK_LLM_BASE_URL"),
            ),

            e2b=E2BConfig(
                api_key=get_value("E2B_API_KEY"),
                template_id=get_value("E2B_TEMPLATE_ID"),
            ),

            langfuse=LangfuseConfig(
                public_key=get_value("LANGFUSE_PUBLIC_KEY"),
                secret_key=get_value("LANGFUSE_SECRET_KEY"),
                host=get_value("LANGFUSE_HOST"),
            ),

            max_revisions=max_revisions,
            random_state=get_int("RANDOM_STATE", 42),
            optimization_max_trainings=optimization_max_trainings,
            coding_max_repairs=coding_max_repairs,

            output_dir=Path(get_value("OUTPUT_DIR") or "outputs"),
            tracking_dir=Path(get_value("TRACKING_DIR") or "tracking"),
        )

    @staticmethod
    def get_provider_config(provider: str) -> ProviderConfig:
        prefix = provider.strip().upper().replace("-", "_")

        return ProviderConfig(
            api_key=get_value_from_env(f"{prefix}_API_KEY"),
            base_url=get_value_from_env(f"{prefix}_BASE_URL"),
        )


def get_value_from_env(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


settings = Settings.from_env()
