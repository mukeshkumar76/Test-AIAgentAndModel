"""Main entry point.

Agent Tester (analyse & test any AI agent):
    python main.py evaluate --spec examples/support_agent_spec.yaml
    python main.py analyze | generate-tests | init-spec | list-probes ...

Built-in chat agent (Azure OpenAI / OpenAI / Groq / Oracle OCI / OpenAI-compatible / Ollama):
    python main.py [chat] [--provider auto|azure|openai|groq|oci|compatible|ollama] [--prompt "..."]
    python main.py providers                  # show which providers are configured
    python main.py providers --models groq    # list a provider's available models
"""

import argparse
import sys
from config import settings
from agent import OpenAIAgent
from llm_providers import PROVIDER_CHOICES, PROVIDERS, describe_status, provider_label, resolve_chain


def print_provider_status() -> None:
    """Show which LLM providers are configured (from environment variables / .env)."""
    print(f"{'Provider':<12} {'Status':<15} {'Model':<34} Required settings")
    print("-" * 110)
    for row in describe_status(settings):
        status = "configured" if row["configured"] else "not set"
        if row["name"] == "ollama":
            status = "running" if row["configured"] else "not running"
        print(f"{row['name']:<12} {status:<15} {row['model'] or '-':<34} {row['requires']}")
    chain = resolve_chain(settings, "auto")
    print(f"\nauto mode order : {' -> '.join(chain) or '(none)'}   (LLM_PROVIDER={settings.llm_provider}, "
          f"LLM_PROVIDER_ORDER={settings.llm_provider_order})")


def list_provider_models(name: str) -> int:
    """List the models a configured provider exposes (GET /models)."""
    provider = PROVIDERS.get(name)
    if provider is None:
        print(f"Unknown provider '{name}'. Choose from: {', '.join(PROVIDERS)}")
        return 1
    if name != "ollama" and not provider.is_configured(settings):
        print(f"{provider_label(name, settings)} is not configured. Set {provider.requirements}.")
        return 1
    try:
        settings.request_timeout = max(settings.request_timeout, 20.0)
        models = sorted(m.id for m in provider.build_client(settings).models.list().data)
    except Exception as exc:
        print(f"Could not list models for {provider_label(name, settings)}: {type(exc).__name__}: {exc}")
        return 1
    print(f"{provider_label(name, settings)} models ({len(models)}):")
    for model_id in models:
        marker = "  <- current" if model_id == provider.get_model(settings) else ""
        print(f"  {model_id}{marker}")
    return 0


def print_banner(agent: OpenAIAgent, ollama_ready: bool) -> None:
    chain = agent.provider_chain()
    print("=" * 65)
    print("   AI Agent Framework (Azure / OpenAI / Groq / OCI / Ollama)")
    print(f"  Target Provider : {provider_label(agent.active_provider, settings)} ({agent.active_model})")
    print(f"  Fallback chain  : {' -> '.join(chain)}")
    print(f"  Ollama Fallback : {'READY (' + settings.ollama_model + ')' if ollama_ready else 'NOT DETECTED'}")
    print("=" * 65)


def interactive_mode(agent: OpenAIAgent) -> None:
    """Run interactive REPL session with the AI Agent."""
    ollama_ready = settings.is_ollama_running()
    print_banner(agent, ollama_ready)
    print("Commands:")
    print("  'exit' / 'quit' / 'q'    -> Exit session")
    print("  'reset' / 'clear'        -> Clear conversation memory")
    print("  'save' [filename.json]   -> Save chat history to JSON")
    print("  'load' [filename.json]   -> Load chat history from JSON")
    print("-" * 65)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue

            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd in {"exit", "quit", "q"}:
                print("\nGoodbye!")
                break

            if cmd in {"reset", "clear"}:
                agent.reset()
                print("\n[Conversation memory has been reset.]")
                continue

            if cmd == "save":
                path = parts[1] if len(parts) > 1 else "chat_history.json"
                print(f"\n[{agent.save_history(path)}]")
                continue

            if cmd == "load":
                path = parts[1] if len(parts) > 1 else "chat_history.json"
                print(f"\n[{agent.load_history(path)}]")
                continue

            print("\nAgent is thinking...")
            response = agent.chat(user_input)
            print(f"\nAgent [{agent.active_provider.upper()} - {agent.active_model}]:\n{response}")

        except KeyboardInterrupt:
            print("\nSession interrupted. Exiting...")
            break
        except Exception as exc:
            print(f"\n[Error]: {exc}")


def single_query_mode(agent: OpenAIAgent, prompt: str) -> None:
    """Execute a single query and print the result."""
    response = agent.chat(prompt)
    print(f"[{agent.active_provider.upper()} - {agent.active_model}]:\n{response}")


def main() -> None:
    from agent_tester.cli import COMMANDS, main as tester_main

    # Model replies can contain characters the Windows console code page cannot encode.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        sys.exit(tester_main(sys.argv[1:]))
    if len(sys.argv) > 1 and sys.argv[1] == "chat":
        sys.argv.pop(1)

    if len(sys.argv) > 1 and sys.argv[1] == "providers":
        if len(sys.argv) > 3 and sys.argv[2] == "--models":
            sys.exit(list_provider_models(sys.argv[3]))
        print_provider_status()
        return

    parser = argparse.ArgumentParser(
        description="Run the built-in AI Agent (Azure OpenAI, OpenAI, Groq, Oracle OCI, any "
                    "OpenAI-compatible API, or local Ollama). For agent testing use: "
                    "main.py evaluate|analyze|generate-tests|init-spec|list-probes. "
                    "Show provider configuration: main.py providers",
    )
    parser.add_argument(
        "-p", "--prompt",
        type=str,
        help="Execute a single prompt non-interactively and print the response.",
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default=None,
        help="Override the model / Azure deployment of the selected (or first configured) provider.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=PROVIDER_CHOICES,
        default=settings.llm_provider if settings.llm_provider in PROVIDER_CHOICES else "auto",
        help="LLM provider. 'auto' tries configured providers in LLM_PROVIDER_ORDER, then Ollama. "
             "Default: LLM_PROVIDER env var or 'auto'.",
    )
    args = parser.parse_args()

    provider = args.provider
    if provider == "auto" and not settings.is_any_cloud_configured():
        if settings.is_ollama_running():
            print("[Info] No cloud provider is configured. Defaulting to local Ollama.")
            provider = "ollama"
        else:
            print("=" * 65)
            print("  NOTICE: No cloud LLM provider is configured and Ollama is not running.")
            print("  Set e.g. GROQ_API_KEY, OPENAI_API_KEY, Azure OpenAI or OCI settings in .env,")
            print("  or run `ollama serve`.  Check with: python main.py providers")
            print("=" * 65)

    if args.model:
        chain = resolve_chain(settings, provider)
        target = provider if provider != "auto" else (chain[0] if chain else "ollama")
        PROVIDERS[target].set_model(settings, args.model)

    agent = OpenAIAgent(preferred_provider=provider)

    if args.prompt:
        single_query_mode(agent, args.prompt)
    else:
        interactive_mode(agent)


if __name__ == "__main__":
    main()
