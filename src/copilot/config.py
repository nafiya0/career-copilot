import os
from dataclasses import dataclass
from pathlib import Path
import yaml
from dotenv import load_dotenv
load_dotenv(override=False)
ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = ROOT_DIR / ".env"
SETTINGS_PATH = ROOT_DIR / "config" / "settings.yaml"

load_dotenv(dotenv_path=ENV_PATH, override=True)


@dataclass(frozen=True)
class AppConfig:
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_provider: str
    llm_timeout_seconds: int
    llm_cache_mode: str
    llm_cache_dir: Path
    settings: dict


def load_config(settings_path: Path = SETTINGS_PATH) -> AppConfig:
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    return AppConfig(
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"),
        llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
        llm_provider=os.getenv("LLM_PROVIDER", "gemini"),
        llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        llm_cache_mode=os.getenv("LLM_CACHE_MODE", "off"),  # off | read_write | read_only
        llm_cache_dir=Path(os.getenv("LLM_CACHE_DIR", ".llm_cache")),
        settings=settings,
    )