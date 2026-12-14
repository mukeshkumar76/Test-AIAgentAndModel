"""Configuration loader for the AI Agent and the Agent Tester's LLM judge.

All provider credentials come from environment variables (or the local, git-ignored .env file).
Supported LLM providers: Azure OpenAI, OpenAI, Groq, Oracle OCI Generative AI, any
OpenAI-compatible endpoint, and local Ollama (fallback). See .env.example.
"""

import json
import os
import urllib.request
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from .env file
ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

_PLACEHOLDER_PREFIXES = ("your_", "your-", "<", "sk-...", "changeme", "replace_me", "xxx")


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def is_real_value(value: str) -> bool:
    """True if a setting holds a real value (not empty and not a template placeholder)."""
    v = (value or "").strip()
    return bool(v) and not v.lower().startswith(_PLACEHOLDER_PREFIXES)


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    # Provider selection: auto | azure | openai | groq | oci | compatible | ollama
    llm_provider: str = Field(default_factory=lambda: _env("LLM_PROVIDER", "auto").lower())
    # Order in which 'auto' tries configured cloud providers (Ollama is always the last fallback)
    llm_provider_order: str = Field(
        default_factory=lambda: _env("LLM_PROVIDER_ORDER", "azure,openai,groq,oci,compatible").lower()
    )

    # OpenAI Settings
    openai_api_key: str = Field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_model: str = Field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    )
    openai_base_url: str = Field(default_factory=lambda: _env("OPENAI_BASE_URL"))  # optional proxy/gateway

    # Groq (OpenAI-compatible API)
    groq_api_key: str = Field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = Field(default_factory=lambda: _env("GROQ_MODEL", "openai/gpt-oss-120b"))
    groq_base_url: str = Field(default_factory=lambda: _env("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))

    # Oracle Cloud (OCI) Generative AI - OpenAI-compatible endpoint
    oci_genai_region: str = Field(default_factory=lambda: _env("OCI_GENAI_REGION"))  # e.g. us-chicago-1
    oci_genai_base_url: str = Field(default_factory=lambda: _env("OCI_GENAI_BASE_URL"))  # overrides region URL
    oci_genai_model: str = Field(default_factory=lambda: _env("OCI_GENAI_MODEL", "meta.llama-3.3-70b-instruct"))
    # api_key | session | user_principal | instance_principal | resource_principal
    oci_genai_auth: str = Field(default_factory=lambda: _env("OCI_GENAI_AUTH", "api_key").lower())
    oci_genai_api_key: str = Field(default_factory=lambda: _env("OCI_GENAI_API_KEY"))
    oci_genai_project_ocid: str = Field(default_factory=lambda: _env("OCI_GENAI_PROJECT_OCID"))
    oci_config_profile: str = Field(default_factory=lambda: _env("OCI_CONFIG_PROFILE", "DEFAULT"))

    # Any other OpenAI-compatible provider (Together, Mistral, DeepSeek, OpenRouter, Fireworks,
    # Gemini's OpenAI endpoint, vLLM, LM Studio, LiteLLM proxy, an internal gateway, ...)
    compatible_name: str = Field(default_factory=lambda: _env("COMPATIBLE_LLM_NAME", "openai-compatible"))
    compatible_base_url: str = Field(default_factory=lambda: _env("COMPATIBLE_LLM_BASE_URL"))
    compatible_api_key: str = Field(default_factory=lambda: _env("COMPATIBLE_LLM_API_KEY"))
    compatible_model: str = Field(default_factory=lambda: _env("COMPATIBLE_LLM_MODEL"))

    # Azure OpenAI Settings
    azure_openai_api_key: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", "")
    )
    azure_openai_endpoint: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", "")
    )
    azure_openai_api_version: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    )
    azure_openai_deployment: str = Field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
    )
    # key (AZURE_OPENAI_API_KEY) | entra (Microsoft Entra ID via azure-identity, no key needed)
    azure_openai_auth: str = Field(default_factory=lambda: _env("AZURE_OPENAI_AUTH", "key").lower())

    # Timeout (seconds) for cloud LLM requests. Short by default so the chat agent falls back
    # quickly; the Agent Tester's judge raises it for long prompts.
    request_timeout: float = Field(
        default_factory=lambda: float(os.getenv("CLOUD_TIMEOUT", "5"))
    )

    temperature: float = Field(
        default_factory=lambda: float(os.getenv("TEMPERATURE", "0.7"))
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("MAX_TOKENS", "2048"))
    )

    # Local Ollama Fallback Settings
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "gemma4")
    )
    enable_ollama_fallback: bool = Field(
        default_factory=lambda: os.getenv("ENABLE_OLLAMA_FALLBACK", "true").lower() in {"true", "1", "yes"}
    )

    # Agent System Prompt
    system_prompt: str = Field(
        default=(
            "You are a helpful, intelligent, and capable AI Agent. "
            "You have access to tools that you can execute when needed to assist the user. "
            "Always be concise, accurate, and structured in your explanations."
        )
    )

    def is_api_key_configured(self) -> bool:
        """Check if a valid OpenAI API key is configured."""
        placeholder_values = {"", "your_openai_api_key_here", "sk-...", "your_actual_openai_api_key_here"}
        return bool(self.openai_api_key and self.openai_api_key.strip() not in placeholder_values)

    def is_azure_openai_configured(self) -> bool:
        """Check whether Azure OpenAI endpoint, deployment and credentials are configured."""
        placeholder_values = {
            "",
            "your_azure_openai_api_key_here",
            "your_azure_openai_endpoint_here",
            "your_deployment_name",
            "https://your-resource.openai.azure.com/",
        }
        values = [self.azure_openai_endpoint, self.azure_openai_api_version, self.azure_openai_deployment]
        if self.azure_openai_auth != "entra":
            values.append(self.azure_openai_api_key)
        return all(value.strip() not in placeholder_values for value in values)

    def is_groq_configured(self) -> bool:
        return is_real_value(self.groq_api_key) and bool(self.groq_model)

    def oci_base_url(self) -> str:
        if self.oci_genai_base_url:
            return self.oci_genai_base_url.rstrip("/")
        if is_real_value(self.oci_genai_region):
            return f"https://inference.generativeai.{self.oci_genai_region}.oci.oraclecloud.com/openai/v1"
        return ""

    def is_oci_configured(self) -> bool:
        if not (self.oci_base_url() and self.oci_genai_model):
            return False
        if self.oci_genai_auth == "api_key":
            return is_real_value(self.oci_genai_api_key)
        return True  # IAM-based auth (needs the oci-genai-auth package at call time)

    def is_compatible_configured(self) -> bool:
        return is_real_value(self.compatible_base_url) and bool(self.compatible_model)

    def is_any_cloud_configured(self) -> bool:
        return any((self.is_azure_openai_configured(), self.is_api_key_configured(), self.is_groq_configured(),
                    self.is_oci_configured(), self.is_compatible_configured()))

    def is_ollama_running(self) -> bool:
        """Check if local Ollama server is accessible."""
        # Derive base host: e.g. http://localhost:11434 from http://localhost:11434/v1
        base_host = self.ollama_base_url.replace("/v1", "").rstrip("/")
        tags_url = f"{base_host}/api/tags"
        try:
            req = urllib.request.Request(tags_url, headers={"User-Agent": "AIAgent/1.0"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def get_ollama_models(self) -> list:
        """Retrieve list of locally downloaded models in Ollama."""
        base_host = self.ollama_base_url.replace("/v1", "").rstrip("/")
        tags_url = f"{base_host}/api/tags"
        try:
            req = urllib.request.Request(tags_url, headers={"User-Agent": "AIAgent/1.0"})
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []


# Global settings instance
settings = Settings()
