from typing import Annotated

from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_RESTING_MESSAGE = "The assistant is resting for today. You can reach Juan José at juanjosezap@gmail.com."


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str
    openai_model: str = "gpt-5-mini"
    cv_source: str
    supabase_url: str | None = None
    supabase_service_key: str | None = None
    resend_api_key: str | None = None
    owner_email: str
    notify_from: str
    booking_url: str
    allowed_origins: Annotated[list[str], NoDecode] = []
    ip_hash_salt: str
    rate_limit_per_hour: int = 30
    daily_token_cap: int = 2_000_000
    max_message_chars: int = 12_000
    max_history_messages: int = 40
    max_total_chars: int = 60_000
    resting_message: str = DEFAULT_RESTING_MESSAGE
    # Vercel sends "Authorization: Bearer $CRON_SECRET" to cron paths. Unset disables /keepalive.
    cron_secret: str | None = None

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v
