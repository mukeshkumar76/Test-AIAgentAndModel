"""Tool-calling chat agent over pluggable LLM providers with automatic fallback.

Providers (see llm_providers.py): Azure OpenAI, OpenAI, Groq, Oracle OCI Generative AI,
any OpenAI-compatible endpoint, and local Ollama as the final fallback.
"""

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from config import Settings, settings
from llm_providers import PROVIDERS, get_provider, provider_label, resolve_chain
from tools import TOOL_DEFINITIONS, TOOL_REGISTRY, execute_tool

logger = logging.getLogger(__name__)


class OpenAIAgent:
    """An agent that talks to any configured LLM provider using the OpenAI chat protocol."""

    def __init__(
        self,
        config: Optional[Settings] = None,
        custom_system_prompt: Optional[str] = None,
        preferred_provider: str = "auto",  # auto | azure | openai | groq | oci | compatible | ollama
        mock_mode: bool = False,
    ):
        self.config = config or settings
        self.system_prompt = custom_system_prompt or self.config.system_prompt
        self.preferred_provider = (preferred_provider or "auto").lower()
        if self.preferred_provider != "auto":
            get_provider(self.preferred_provider)  # validate early
        self.mock_mode = mock_mode

        self.tools = list(TOOL_DEFINITIONS)
        self.tool_registry = dict(TOOL_REGISTRY)

        # Lazily created clients, keyed by provider name
        self._clients: Dict[str, Any] = {}
        # Providers that failed during this conversation are skipped until reset()
        self._failed_providers: set = set()

        chain = self.provider_chain()
        self.active_provider: str = chain[0] if chain else self.preferred_provider
        self.active_model: str = (
            PROVIDERS[self.active_provider].get_model(self.config)
            if self.active_provider in PROVIDERS else ""
        )

        # Initialize conversation history with system prompt
        self.messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt}
        ]

        # Tool calls made during the most recent chat() turn (used for tracing/testing)
        self.last_tool_calls: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ providers
    def provider_chain(self) -> List[str]:
        """Providers this agent will try, in order."""
        return resolve_chain(self.config, self.preferred_provider)

    def client_for(self, name: str) -> Any:
        """Lazily build (and cache) the client for a provider."""
        if name not in self._clients:
            self._clients[name] = PROVIDERS[name].build_client(self.config)
        return self._clients[name]

    # Backwards-compatible accessors
    @property
    def azure_openai_client(self) -> Any:
        return self.client_for("azure") if self.config.is_azure_openai_configured() else None

    @property
    def openai_client(self) -> Any:
        return self.client_for("openai") if self.config.is_api_key_configured() else None

    @property
    def ollama_client(self) -> Any:
        return self.client_for("ollama")

    @property
    def _fallback_active(self) -> bool:
        return bool(self._failed_providers)

    @_fallback_active.setter
    def _fallback_active(self, value: bool) -> None:
        if not value:
            self._failed_providers.clear()

    def register_tool(
        self,
        name: str,
        function: Callable[..., Any],
        schema: Dict[str, Any],
    ) -> None:
        """Register a custom tool function and its schema."""
        self.tool_registry[name] = function
        self.tools.append(schema)

    def reset(self) -> None:
        """Clear conversation history and restore system prompt."""
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self._failed_providers.clear()

    def save_history(self, file_path: str = "chat_history.json") -> str:
        """Export current conversation history to JSON."""
        target = Path(file_path)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(self.messages, f, indent=2, ensure_ascii=False)
        return f"Saved conversation history ({len(self.messages)} entries) to '{file_path}'."

    def load_history(self, file_path: str = "chat_history.json") -> str:
        """Load conversation history from JSON."""
        target = Path(file_path)
        if not target.exists():
            return f"Error: File '{file_path}' does not exist."
        with open(target, "r", encoding="utf-8") as f:
            self.messages = json.load(f)
        return f"Loaded conversation history ({len(self.messages)} entries) from '{file_path}'."

    def _call_completion(
        self,
        client: OpenAI,
        model: str,
        messages: Optional[List[Dict[str, Any]]] = None,
        use_tools: bool = True,
        temperature: Optional[float] = None,
    ) -> Any:
        """Perform a single completion call (with tools unless disabled)."""
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": self.messages if messages is None else messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens,
        }
        if use_tools and self.tools:
            kwargs["tools"] = self.tools
        return client.chat.completions.create(**kwargs)

    def _get_completion_with_fallback(
        self,
        messages: Optional[List[Dict[str, Any]]] = None,
        use_tools: bool = True,
        temperature: Optional[float] = None,
    ) -> tuple[Any, str, str]:
        """Obtain a completion from the first provider in the chain that answers.

        Unconfigured providers are skipped; a provider that errors is skipped for the rest of the
        conversation (until reset()) and the next one is tried, ending with local Ollama.
        """
        call_opts = {"messages": messages, "use_tools": use_tools, "temperature": temperature}
        chain = self.provider_chain()
        candidates = [n for n in chain if n not in self._failed_providers] or chain
        errors: List[str] = []

        for index, name in enumerate(candidates):
            provider = PROVIDERS[name]
            label = provider_label(name, self.config)
            if name != "ollama" and not provider.is_configured(self.config):
                errors.append(f"{label}: not configured (needs {provider.requirements})")
                continue
            model = provider.get_model(self.config)
            try:
                response = self._call_completion(self.client_for(name), model, **call_opts)
                return response, name, model
            except Exception as err:
                logger.warning("%s completion error: %s", label, err)
                errors.append(f"{label}: {type(err).__name__}: {err}")
                self._failed_providers.add(name)
                remaining = candidates[index + 1:]
                if not remaining:
                    break
                nxt = remaining[0]
                print(f"\n[Fallback Triggered]: {label} failed ({type(err).__name__}).")
                print(f"\n[Fallback]: Switching to {provider_label(nxt, self.config)} "
                      f"(model: {PROVIDERS[nxt].get_model(self.config)})...\n")

        detail = "\n".join(f"  - {e}" for e in errors) or "  - no provider is configured"
        hint = ""
        if "ollama" in candidates:
            hint = ("\nMake sure Ollama is running (`ollama serve`) and the model is downloaded "
                    f"(`ollama pull {self.config.ollama_model}`), or configure a cloud provider in .env.")
        elif not self.config.enable_ollama_fallback:
            hint = "\n(Ollama fallback is disabled: ENABLE_OLLAMA_FALLBACK=false)"
        raise RuntimeError(f"No LLM provider could answer (tried: {', '.join(candidates)}).\n{detail}{hint}")

    def complete(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
    ) -> tuple[str, str, str]:
        """One-shot completion without tools or history (used by the evaluator/judge).

        Returns (text, provider, model) and does not modify the agent's conversation.
        """
        response, provider, model = self._get_completion_with_fallback(
            messages=messages, use_tools=False, temperature=temperature
        )
        return response.choices[0].message.content or "", provider, model

    def chat(self, user_input: str, max_tool_iterations: int = 10) -> str:
        """Send a message to the agent and receive the response.

        Handles reasoning, tool calling, and automatic OpenAI -> Ollama fallback.
        """
        # Append user message
        self.messages.append({"role": "user", "content": user_input})
        self.last_tool_calls = []

        iteration = 0
        while iteration < max_tool_iterations:
            iteration += 1

            try:
                response, provider, model = self._get_completion_with_fallback()
                self.active_provider = provider
                self.active_model = model
            except Exception as exc:
                error_msg = f"[Agent Error]: {str(exc)}"
                logger.error(error_msg)
                return error_msg

            choice = response.choices[0]
            message = choice.message

            # Check if the model requested tool calls
            if message.tool_calls:
                # Add assistant message with tool calls to conversation history
                self.messages.append(message.model_dump(exclude_unset=True))

                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    raw_args = tool_call.function.arguments

                    args_error: Optional[str] = None
                    try:
                        args = json.loads(raw_args) if raw_args else {}
                        if not isinstance(args, dict):
                            raise json.JSONDecodeError("arguments must be a JSON object", raw_args, 0)
                    except json.JSONDecodeError as exc:
                        args = {}
                        args_error = f"Invalid JSON arguments for tool '{fn_name}': {exc}"

                    print(f"  [{provider.upper()} Tool Call] -> {fn_name}({args})")
                    self.last_tool_calls.append({"name": fn_name, "arguments": args})

                    # Execute the tool (report malformed arguments back to the model)
                    if args_error:
                        tool_result = json.dumps({"error": args_error})
                    elif fn_name in self.tool_registry:
                        try:
                            tool_result = str(self.tool_registry[fn_name](**args))
                        except Exception as e:
                            tool_result = json.dumps({"error": f"Tool execution error: {e}"})
                    else:
                        tool_result = execute_tool(fn_name, args)

                    # Append tool result to messages
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": fn_name,
                        "content": tool_result,
                    })

                # Loop back so the model can process the tool results
                continue

            # Final assistant response
            content = message.content or ""
            self.messages.append({"role": "assistant", "content": content})
            return content

        return "Agent exceeded maximum tool call iterations."
