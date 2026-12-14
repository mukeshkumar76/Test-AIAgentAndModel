"""Pluggable LLM provider registry.

Every provider here speaks the OpenAI Chat Completions protocol (natively or through an
OpenAI-compatible endpoint), so the agent loop, tool calling and the Agent Tester's judge work
the same way for all of them.

    azure       Azure OpenAI                      AzureOpenAI client, API key or Microsoft Entra ID
    openai      OpenAI                            OPENAI_API_KEY (optional OPENAI_BASE_URL)
    groq        Groq                              GROQ_API_KEY  ->  https://api.groq.com/openai/v1
    oci         Oracle Cloud Generative AI        OCI_GENAI_API_KEY or OCI IAM auth (oci-genai-auth)
    compatible  Any OpenAI-compatible endpoint    COMPATIBLE_LLM_BASE_URL / _API_KEY / _MODEL
    ollama      Local Ollama (fallback)           OLLAMA_BASE_URL / OLLAMA_MODEL

Credentials are read from environment variables only (see config.py / .env.example).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from openai import AzureOpenAI, OpenAI

from config import Settings


@dataclass(frozen=True)
class Provider:
    name: str
    label: str
    is_configured: Callable[[Settings], bool]
    get_model: Callable[[Settings], str]
    set_model: Callable[[Settings, str], None]
    build_client: Callable[[Settings], Any]
    requirements: str  # what must be set, shown in error messages


# ---------------------------------------------------------------------------
# Client factories
# ---------------------------------------------------------------------------
def _azure_client(cfg: Settings) -> AzureOpenAI:
    common = dict(azure_endpoint=cfg.azure_openai_endpoint, api_version=cfg.azure_openai_api_version,
                  timeout=cfg.request_timeout)
    if cfg.azure_openai_auth == "entra":
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # type: ignore
        except ImportError as exc:
            raise RuntimeError("AZURE_OPENAI_AUTH=entra needs: pip install azure-identity") from exc
        token_provider = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")
        return AzureOpenAI(azure_ad_token_provider=token_provider, **common)
    return AzureOpenAI(api_key=cfg.azure_openai_api_key, **common)


def _openai_client(cfg: Settings) -> OpenAI:
    kwargs: Dict[str, Any] = {"api_key": cfg.openai_api_key, "timeout": cfg.request_timeout}
    if cfg.openai_base_url:
        kwargs["base_url"] = cfg.openai_base_url
    return OpenAI(**kwargs)


def _groq_client(cfg: Settings) -> OpenAI:
    return OpenAI(api_key=cfg.groq_api_key, base_url=cfg.groq_base_url, timeout=cfg.request_timeout)


_OCI_IAM_AUTH = {
    "session": "OciSessionAuth",
    "user_principal": "OciUserPrincipalAuth",
    "instance_principal": "OciInstancePrincipalAuth",
    "resource_principal": "OciResourcePrincipalAuth",
}


def _oci_client(cfg: Settings) -> OpenAI:
    kwargs: Dict[str, Any] = {"base_url": cfg.oci_base_url(), "timeout": cfg.request_timeout}
    if cfg.oci_genai_project_ocid:
        kwargs["project"] = cfg.oci_genai_project_ocid  # sent as the OpenAI-Project header
    mode = cfg.oci_genai_auth
    if mode == "api_key":
        return OpenAI(api_key=cfg.oci_genai_api_key, **kwargs)
    if mode not in _OCI_IAM_AUTH:
        raise RuntimeError(f"OCI_GENAI_AUTH must be api_key or one of {sorted(_OCI_IAM_AUTH)}, got '{mode}'")
    try:
        import httpx
        import oci_openai  # type: ignore  # provided by: pip install oci-genai-auth
    except ImportError as exc:
        raise RuntimeError(f"OCI_GENAI_AUTH={mode} needs: pip install oci-genai-auth") from exc
    auth_cls = getattr(oci_openai, _OCI_IAM_AUTH[mode])
    if mode in ("session", "user_principal"):
        try:
            auth = auth_cls(profile_name=cfg.oci_config_profile)
        except TypeError:
            auth = auth_cls()
    else:
        auth = auth_cls()
    return OpenAI(api_key="not-used", http_client=httpx.Client(auth=auth, timeout=cfg.request_timeout), **kwargs)


def _compatible_client(cfg: Settings) -> OpenAI:
    return OpenAI(api_key=cfg.compatible_api_key or "not-needed", base_url=cfg.compatible_base_url,
                  timeout=cfg.request_timeout)


def _ollama_client(cfg: Settings) -> OpenAI:
    return OpenAI(base_url=cfg.ollama_base_url, api_key="ollama", timeout=60.0)


def _setter(field: str) -> Callable[[Settings, str], None]:
    return lambda cfg, value: setattr(cfg, field, value)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
PROVIDERS: Dict[str, Provider] = {
    "azure": Provider(
        "azure", "Azure OpenAI", lambda c: c.is_azure_openai_configured(),
        lambda c: c.azure_openai_deployment, _setter("azure_openai_deployment"), _azure_client,
        "AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION and "
        "AZURE_OPENAI_API_KEY (or AZURE_OPENAI_AUTH=entra)"),
    "openai": Provider(
        "openai", "OpenAI", lambda c: c.is_api_key_configured(),
        lambda c: c.openai_model, _setter("openai_model"), _openai_client, "OPENAI_API_KEY"),
    "groq": Provider(
        "groq", "Groq", lambda c: c.is_groq_configured(),
        lambda c: c.groq_model, _setter("groq_model"), _groq_client, "GROQ_API_KEY (and optionally GROQ_MODEL)"),
    "oci": Provider(
        "oci", "Oracle OCI Generative AI", lambda c: c.is_oci_configured(),
        lambda c: c.oci_genai_model, _setter("oci_genai_model"), _oci_client,
        "OCI_GENAI_REGION (or OCI_GENAI_BASE_URL), OCI_GENAI_MODEL and OCI_GENAI_API_KEY "
        "(or OCI_GENAI_AUTH=session|user_principal|instance_principal|resource_principal)"),
    "compatible": Provider(
        "compatible", "OpenAI-compatible", lambda c: c.is_compatible_configured(),
        lambda c: c.compatible_model, _setter("compatible_model"), _compatible_client,
        "COMPATIBLE_LLM_BASE_URL and COMPATIBLE_LLM_MODEL (COMPATIBLE_LLM_API_KEY if required)"),
    "ollama": Provider(
        "ollama", "Ollama (local)", lambda c: True,
        lambda c: c.ollama_model, _setter("ollama_model"), _ollama_client, "a running `ollama serve`"),
}

CLOUD_PROVIDERS = [name for name in PROVIDERS if name != "ollama"]
PROVIDER_CHOICES = ["auto"] + list(PROVIDERS)


def get_provider(name: str) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ValueError(f"Unknown LLM provider '{name}'. Choose one of: {', '.join(PROVIDER_CHOICES)}") from None


def provider_label(name: str, cfg: Settings) -> str:
    p = PROVIDERS.get(name)
    if p is None:
        return name
    return cfg.compatible_name if name == "compatible" and cfg.compatible_name else p.label


def auto_order(cfg: Settings) -> List[str]:
    """Cloud providers in the configured preference order (unknown names ignored, rest appended)."""
    order = [n.strip() for n in cfg.llm_provider_order.split(",") if n.strip() in CLOUD_PROVIDERS]
    return order + [n for n in CLOUD_PROVIDERS if n not in order]


def configured_cloud_providers(cfg: Settings) -> List[str]:
    return [n for n in auto_order(cfg) if PROVIDERS[n].is_configured(cfg)]


def resolve_chain(cfg: Settings, preferred: str) -> List[str]:
    """Providers to try, in order, for a request.

    auto        -> every configured cloud provider in LLM_PROVIDER_ORDER, then Ollama (if fallback on)
    <provider>  -> that provider, then Ollama (if fallback on)
    ollama      -> Ollama only
    """
    preferred = (preferred or "auto").lower()
    if preferred == "auto":
        preferred = cfg.llm_provider if cfg.llm_provider in PROVIDERS else "auto"
    if preferred == "ollama":
        return ["ollama"]
    if preferred == "auto":
        chain = configured_cloud_providers(cfg)
    else:
        get_provider(preferred)
        chain = [preferred]
    if cfg.enable_ollama_fallback:
        chain.append("ollama")
    return chain


def describe_status(cfg: Settings) -> List[Dict[str, Any]]:
    """Configuration status of every provider (no network calls except the Ollama probe)."""
    rows = []
    for name, p in PROVIDERS.items():
        configured = cfg.is_ollama_running() if name == "ollama" else p.is_configured(cfg)
        rows.append({"name": name, "label": provider_label(name, cfg), "configured": configured,
                     "model": p.get_model(cfg), "requires": p.requirements})
    return rows
