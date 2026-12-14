import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

from agent import OpenAIAgent
from config import Settings


class AzureOpenAIProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            openai_api_key="",
            azure_openai_api_key="test-key",
            azure_openai_endpoint="https://test-resource.openai.azure.com/",
            azure_openai_api_version="2024-10-21",
            azure_openai_deployment="chat-deployment",
            azure_openai_auth="key",
            enable_ollama_fallback=False,
            # keep the test hermetic: ignore any other providers configured on this machine
            llm_provider="auto",
            groq_api_key="",
            oci_genai_region="",
            oci_genai_base_url="",
            compatible_base_url="",
            request_timeout=5.0,
        )

    def test_auto_uses_azure_deployment(self) -> None:
        agent = OpenAIAgent(config=self.settings, preferred_provider="auto")
        expected_response = object()

        with patch("llm_providers.AzureOpenAI") as azure_openai:
            azure_openai.return_value.chat.completions.create.return_value = (
                expected_response
            )

            response, provider, model = agent._get_completion_with_fallback()

        self.assertIs(response, expected_response)
        self.assertEqual(provider, "azure")
        self.assertEqual(model, "chat-deployment")
        azure_openai.assert_called_once_with(
            api_key="test-key",
            azure_endpoint="https://test-resource.openai.azure.com/",
            api_version="2024-10-21",
            timeout=5.0,
        )
        azure_openai.return_value.chat.completions.create.assert_called_once()
        call_kwargs = (
            azure_openai.return_value.chat.completions.create.call_args.kwargs
        )
        self.assertEqual(call_kwargs["model"], "chat-deployment")

    def test_azure_is_not_configured_without_deployment(self) -> None:
        self.settings.azure_openai_deployment = ""

        self.assertFalse(self.settings.is_azure_openai_configured())

    def test_azure_request_failure_falls_back_to_ollama(self) -> None:
        self.settings.enable_ollama_fallback = True
        agent = OpenAIAgent(config=self.settings, preferred_provider="auto")
        agent._clients["azure"] = Mock()
        agent._clients["azure"].chat.completions.create.side_effect = RuntimeError(
            "Azure unavailable"
        )
        agent._clients["ollama"] = Mock()
        expected_response = object()
        agent._clients["ollama"].chat.completions.create.return_value = expected_response

        with redirect_stdout(StringIO()):
            response, provider, model = agent._get_completion_with_fallback()

        self.assertIs(response, expected_response)
        self.assertEqual(provider, "ollama")
        self.assertEqual(model, self.settings.ollama_model)


if __name__ == "__main__":
    unittest.main()
