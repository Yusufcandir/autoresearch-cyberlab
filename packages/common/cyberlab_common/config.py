"""Platform configuration (spec section 11.3).

Non-secret settings come from environment variables. Secrets must come from a
secret store (or a mode-600 `.env` on the host); when a required value is missing,
the affected feature is blocked rather than falling back to an insecure default.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class SchedulerBackend(StrEnum):
    NONE = "none"
    SLURM = "slurm"
    LOCAL_LOCK = "local_lock"  # single-GPU file lock while no Slurm exists
    LOCAL_TEST = "local_test"


class SandboxBackend(StrEnum):
    NONE = "none"
    ISOLATED_VM = "isolated_vm"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"

    # Secrets and connection strings: no defaults on purpose.
    database_url: SecretStr | None = None
    secret_key: SecretStr | None = None
    redis_url: SecretStr | None = None  # optional; the job queue lives in the database
    mlflow_tracking_uri: str | None = None
    artifact_store_uri: str | None = None

    # LLM gateway
    llm_provider: str | None = None  # "claude", "gemini", "ollama" or "fake"
    llm_token_budget: int = Field(default=0, ge=0)
    anthropic_api_key: SecretStr | None = None
    claude_model: str = "claude-opus-5-5"
    # thinking depth; thinking is billed as output, and writing prose does not need "high"
    claude_effort: str = Field(default="medium", pattern="^(low|medium|high|xhigh|max)$")
    # Per-study LLM spending limit in US dollars (0 = no limit); warnings at 50/80/100%.
    llm_usd_budget: float = Field(default=10.0, ge=0)
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-3.8-flash"
    # Tried in order when the main model is overloaded (HTTP 503/429) or times out.
    gemini_fallback_models: str = ""
    # 0 (default): every Gemini model is tried before the local model takes over. A value > 0
    # hands over to a ready local model after Gemini has been busy this many seconds.
    gemini_handover_seconds: float = Field(default=0, ge=0)
    # 0 (default): Gemini is tried again on every call. A value > 0 keeps later calls on the
    # local model for this many seconds after Gemini failed.
    gemini_cooldown_seconds: float = Field(default=0, ge=0)
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b-instruct"
    # Context window sent to Ollama. Its default (2-4k tokens) silently cuts long writing
    # prompts (facts, papers, results), which ruins drafts; qwen2.5 supports 32k.
    ollama_num_ctx: int = Field(default=32768, ge=2048)
    # Let a local reasoning model think before it answers: better judgement, minutes per call.
    ollama_think: bool = False
    # A second local model that reviews the first one's experiment proposals. Empty: the same
    # model reviews itself, so both can share a mistake.
    ollama_review_model: str | None = None
    # Large datasets: BENIGN rows kept per dataset (attack classes are never sampled) and the
    # most training rows a tuning trial uses. Both are stated in the paper's Methodology.
    benign_row_cap: int = Field(default=400_000, ge=1_000)
    # rows kept per attack class (huge NetFlow sets have millions per class); smaller values
    # make studies much faster and are stated in the paper
    class_row_cap: int = Field(default=400_000, ge=1_000)
    tuning_max_rows: int = Field(default=200_000, ge=1_000)
    # literature: verified papers kept per study (journal papers usually cite 30-50)
    literature_max_papers: int = Field(default=40, ge=5, le=120)
    # critic-and-revise rounds when a paid model (Claude) writes; free models use 3
    paid_writing_review_rounds: int = Field(default=1, ge=0, le=3)
    llm_timeout_seconds: float = Field(default=300, gt=0)

    # Literature services (polite pool contact is optional and never required)
    literature_contact_email: str | None = None
    # free key: 10 times the daily searches, and not shared with everyone on the same network
    openalex_api_key: SecretStr | None = None

    # Compute
    scheduler_backend: SchedulerBackend = SchedulerBackend.NONE
    slurm_partition: str | None = None
    gpu_job_max_minutes: int = Field(default=60, gt=0)
    max_project_storage_gb: int = Field(default=50, gt=0)
    use_gpu: bool = False
    # CPU-only experiments that may run at the same time (GPU jobs always run one at a time).
    cpu_job_slots: int = Field(default=3, ge=1, le=16)
    data_dir: Path = Path("./var")

    sandbox_backend: SandboxBackend = SandboxBackend.NONE
    # Must default to false (spec 11.3).
    allow_restricted_execution: bool = False

    approval_policy_version: str = "1"
    audit_log_destination: str | None = None
    # Where health-check problems are posted (ntfy topic URL, Slack or Discord webhook).
    alert_webhook: str | None = None

    @property
    def artifact_root(self) -> Path:
        uri = self.artifact_store_uri
        if uri and uri.startswith("file:"):
            return Path(uri.removeprefix("file://").removeprefix("file:"))
        return self.data_dir / "artifacts"

    @property
    def dataset_root(self) -> Path:
        return self.data_dir / "datasets"

    def missing_required(self) -> list[str]:
        """Names of settings that must be set before the control plane is 'ready'."""
        required = {
            "DATABASE_URL": self.database_url,
            "SECRET_KEY": self.secret_key,
            "AUDIT_LOG_DESTINATION": self.audit_log_destination,
        }
        return [name for name, value in required.items() if value is None]


class IsolationRequiredError(RuntimeError):
    """Raised when restricted execution is requested without an isolated host (AT-12)."""

    code = "BLOCKED: ISOLATION_REQUIRED"


def require_isolated_execution(settings: Settings) -> None:
    """Gate for any restricted (untrusted) task. Never falls back to the shared GPU host."""
    if not settings.allow_restricted_execution or settings.sandbox_backend is SandboxBackend.NONE:
        raise IsolationRequiredError(IsolationRequiredError.code)
