"""Tests for the pluggable LLM provider layer (Azure OpenAI, OpenAI, Groq, OCI, compatible, Ollama)."""

import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import OpenAIAgent  # noqa: E402
from config import Settings, is_real_value  # noqa: E402
from llm_providers import PROVIDERS, auto_order, configured_cloud_providers, resolve_chain  # noqa: E402

BLANK = dict(
    llm_provider="auto", llm_provider_order="azure,openai,groq,oci,compatible",
    openai_api_key="", azure_openai_api_key="", azure_openai_endpoint="", azure_openai_deployment="",
    azure_openai_auth="key", groq_api_key="", oci_genai_region="", oci_genai_base_url="", oci_genai_api_key="",
    oci_genai_auth="api_key", oci_genai_project_ocid="", compatible_base_url="", compatible_api_key="",
    compatible_model="", enable_ollama_fallback=True, request_timeout=5.0,
)


def make_settings(**overrides) -> Settings:
    return Settings(**{**BLANK, **overrides})


def fake_response(text: str):
    return Mock(choices=[Mock(message=Mock(content=text, tool_calls=None))])


class ConfigTests(unittest.TestCase):
    def test_placeholders_are_not_real_values(self):
        for v in ("", "  ", "your_groq_api_key_here", "<key>", "sk-...", "changeme"):
            self.assertFalse(is_real_value(v), v)
        self.assertTrue(is_real_value("gsk_abc123"))

    def test_provider_detection(self):
        self.assertFalse(make_settings().is_any_cloud_configured())
        self.assertTrue(make_settings(groq_api_key="gsk_x").is_groq_configured())
        self.assertFalse(make_settings(groq_api_key="your_groq_api_key_here").is_groq_configured())
        oci = make_settings(oci_genai_region="us-chicago-1", oci_genai_api_key="sk-oci-123")
        self.assertTrue(oci.is_oci_configured())
        self.assertEqual(oci.oci_base_url(),
                         "https://inference.generativeai.us-chicago-1.oci.oraclecloud.com/openai/v1")
        self.assertTrue(make_settings(oci_genai_region="us-chicago-1", oci_genai_auth="session").is_oci_configured())
        self.assertFalse(make_settings(oci_genai_region="us-chicago-1").is_oci_configured())  # api_key mode, no key
        self.assertTrue(make_settings(compatible_base_url="http://x/v1", compatible_model="m").is_compatible_configured())
        entra = make_settings(azure_openai_endpoint="https://r.openai.azure.com/", azure_openai_deployment="d",
                              azure_openai_auth="entra")
        self.assertTrue(entra.is_azure_openai_configured())  # no key needed with Entra ID


class ChainTests(unittest.TestCase):
    def test_auto_chain_follows_order_and_ends_with_ollama(self):
        cfg = make_settings(groq_api_key="gsk_x", openai_api_key="sk-real-key-1234567890",
                            llm_provider_order="groq,openai")
        self.assertEqual(auto_order(cfg)[:2], ["groq", "openai"])
        self.assertEqual(resolve_chain(cfg, "auto"), ["groq", "openai", "ollama"])
        cfg.enable_ollama_fallback = False
        self.assertEqual(resolve_chain(cfg, "auto"), ["groq", "openai"])

    def test_explicit_and_env_selected_provider(self):
        cfg = make_settings(groq_api_key="gsk_x")
        self.assertEqual(resolve_chain(cfg, "groq"), ["groq", "ollama"])
        self.assertEqual(resolve_chain(cfg, "ollama"), ["ollama"])
        cfg.llm_provider = "groq"  # LLM_PROVIDER env var
        self.assertEqual(resolve_chain(cfg, "auto"), ["groq", "ollama"])
        with self.assertRaises(ValueError):
            resolve_chain(cfg, "bogus")

    def test_no_cloud_configured(self):
        self.assertEqual(configured_cloud_providers(make_settings()), [])
        self.assertEqual(resolve_chain(make_settings(), "auto"), ["ollama"])


class ClientTests(unittest.TestCase):
    def test_groq_client(self):
        cfg = make_settings(groq_api_key="gsk_test")
        client = PROVIDERS["groq"].build_client(cfg)
        self.assertEqual(str(client.base_url).rstrip("/"), "https://api.groq.com/openai/v1")
        self.assertEqual(client.api_key, "gsk_test")
        self.assertEqual(PROVIDERS["groq"].get_model(cfg), cfg.groq_model)

    def test_oci_api_key_client_sets_project(self):
        cfg = make_settings(oci_genai_region="eu-frankfurt-1", oci_genai_api_key="sk-oci",
                            oci_genai_project_ocid="ocid1.generativeaiproject.oc1.x")
        client = PROVIDERS["oci"].build_client(cfg)
        self.assertIn("eu-frankfurt-1.oci.oraclecloud.com/openai/v1", str(client.base_url))
        self.assertEqual(client.project, "ocid1.generativeaiproject.oc1.x")
        self.assertEqual(client.api_key, "sk-oci")

    def test_oci_iam_auth_uses_signer(self):
        cfg = make_settings(oci_genai_region="us-chicago-1", oci_genai_auth="session", oci_config_profile="DEV")
        fake_module = Mock()
        with patch.dict(sys.modules, {"oci_openai": fake_module}):
            client = PROVIDERS["oci"].build_client(cfg)
        fake_module.OciSessionAuth.assert_called_once_with(profile_name="DEV")
        self.assertEqual(client.api_key, "not-used")

    def test_oci_iam_without_package_explains(self):
        cfg = make_settings(oci_genai_region="us-chicago-1", oci_genai_auth="instance_principal")
        with patch.dict(sys.modules, {"oci_openai": None}):
            with self.assertRaisesRegex(RuntimeError, "oci-genai-auth"):
                PROVIDERS["oci"].build_client(cfg)

    def test_compatible_client(self):
        cfg = make_settings(compatible_base_url="https://api.together.xyz/v1", compatible_model="m",
                            compatible_api_key="k")
        client = PROVIDERS["compatible"].build_client(cfg)
        self.assertIn("api.together.xyz", str(client.base_url))


class AgentFallbackTests(unittest.TestCase):
    def test_falls_through_cloud_providers_then_succeeds(self):
        cfg = make_settings(openai_api_key="sk-real-key-1234567890", groq_api_key="gsk_x",
                            llm_provider_order="openai,groq")
        agent = OpenAIAgent(config=cfg, preferred_provider="auto")
        agent._clients["openai"] = Mock()
        agent._clients["openai"].chat.completions.create.side_effect = RuntimeError("429 no credits")
        agent._clients["groq"] = Mock()
        agent._clients["groq"].chat.completions.create.return_value = fake_response("pong")
        with redirect_stdout(StringIO()) as out:
            text, provider, model = agent.complete([{"role": "user", "content": "ping"}])
        self.assertEqual((text, provider, model), ("pong", "groq", cfg.groq_model))
        self.assertIn("Switching to Groq", out.getvalue())
        # failed provider is skipped for the rest of the conversation...
        agent.complete([{"role": "user", "content": "again"}])
        self.assertEqual(agent._clients["openai"].chat.completions.create.call_count, 1)
        # ...until reset()
        agent.reset()
        self.assertFalse(agent._fallback_active)

    def test_error_lists_every_provider(self):
        cfg = make_settings(groq_api_key="gsk_x", enable_ollama_fallback=False)
        agent = OpenAIAgent(config=cfg, preferred_provider="groq")
        agent._clients["groq"] = Mock()
        agent._clients["groq"].chat.completions.create.side_effect = RuntimeError("404 model not found")
        with self.assertRaisesRegex(RuntimeError, "Groq: RuntimeError: 404 model not found"):
            agent.complete([{"role": "user", "content": "x"}])

    def test_unconfigured_explicit_provider_reports_requirements(self):
        agent = OpenAIAgent(config=make_settings(enable_ollama_fallback=False), preferred_provider="oci")
        with self.assertRaisesRegex(RuntimeError, "OCI_GENAI_REGION"):
            agent.complete([{"role": "user", "content": "x"}])

    def test_chat_with_tools_on_groq(self):
        cfg = make_settings(groq_api_key="gsk_x")
        agent = OpenAIAgent(config=cfg, preferred_provider="groq")
        tool_call = Mock(id="call_1")
        tool_call.function.name = "calculate"
        tool_call.function.arguments = '{"expression": "0.15 * 240"}'
        first = Mock(content=None, tool_calls=[tool_call])
        first.model_dump.return_value = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "calculate", "arguments": "{}"}}]}
        client = Mock()
        client.chat.completions.create.side_effect = [Mock(choices=[Mock(message=first)]), fake_response("36")]
        agent._clients["groq"] = client
        with redirect_stdout(StringIO()):
            self.assertEqual(agent.chat("15% of 240?"), "36")
        self.assertEqual(agent.active_provider, "groq")
        self.assertEqual(agent.last_tool_calls[0]["name"], "calculate")
        self.assertIn('"result": 36.0', agent.messages[-2]["content"])


class LLMAdapterTests(unittest.TestCase):
    def test_llm_adapter_keeps_history_and_traces_tools(self):
        from agent_tester.adapters import build_adapter
        with patch("config.Settings", lambda: make_settings(groq_api_key="gsk_x")):
            adapter = build_adapter({"type": "llm", "provider": "groq", "model": "openai/gpt-oss-20b",
                                     "system_prompt": "SYS", "temperature": 0})
        client = Mock()
        client.chat.completions.create.side_effect = [fake_response("hi"), fake_response("again")]
        adapter.client = client
        session = adapter.new_session()
        session.send("one")
        resp = session.send("two")
        sent = client.chat.completions.create.call_args.kwargs
        self.assertEqual(sent["model"], "openai/gpt-oss-20b")
        self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user", "assistant", "user"])
        self.assertTrue(resp.tools_traced)
        self.assertEqual(adapter.introspect()["system_prompt"], "SYS")
        self.assertEqual(adapter.describe(), "llm:groq:openai/gpt-oss-20b")

    def test_llm_adapter_rejects_unconfigured_provider(self):
        from agent_tester.adapters import build_adapter
        with patch("config.Settings", lambda: make_settings()):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                build_adapter({"type": "llm", "provider": "groq"})


if __name__ == "__main__":
    unittest.main()
