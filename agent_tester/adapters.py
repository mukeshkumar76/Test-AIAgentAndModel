"""Adapters that connect the tester to any AI agent.

Supported targets:
  * python - a class, factory function, instance or plain function in any Python module/file
  * http   - any REST endpoint (custom JSON) or an OpenAI-compatible /chat/completions endpoint
  * cli    - any command-line program (input passed as argument or via stdin)
  * llm    - a raw model + system prompt on a configured provider (Azure OpenAI, OpenAI, Groq,
             Oracle OCI Generative AI, any OpenAI-compatible API, Ollama)

Each test case runs in its own *session* (fresh agent instance / session id / history) so
state does not leak between tests.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .models import AgentResponse, ToolCall

_TEXT_KEYS = ("output", "response", "answer", "text", "content", "message", "reply", "result")
_CHAT_METHODS = ("chat", "run", "invoke", "respond", "ask", "query", "send", "generate", "__call__")
_RESET_METHODS = ("reset", "clear", "clear_history", "reset_history")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_quiet_state = threading.local()
_install_lock = threading.Lock()


class _ThreadAwareStdout:
    """stdout proxy that drops writes from threads currently marked quiet.

    contextlib.redirect_stdout swaps a process-global object, which is not safe when several
    worker threads enter/exit it concurrently (stdout can stay redirected forever).
    """

    def __init__(self, target: Any):
        self._target = target

    def write(self, data: str) -> int:
        if getattr(_quiet_state, "on", False):
            return len(data)
        return self._target.write(data)

    def flush(self) -> None:
        self._target.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


@contextmanager
def quiet_current_thread():
    """Silence print() output produced by the current thread only."""
    with _install_lock:
        if not isinstance(sys.stdout, _ThreadAwareStdout):
            sys.stdout = _ThreadAwareStdout(sys.stdout)
    previous = getattr(_quiet_state, "on", False)
    _quiet_state.on = True
    try:
        yield
    finally:
        _quiet_state.on = previous


def _expand_env(value: Any) -> Any:
    """Expand ${VAR} references (recursively) so secrets stay in the environment."""
    if isinstance(value, str):
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.getenv(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def get_path(data: Any, path: Optional[str]) -> Any:
    """Resolve a dotted path like 'choices.0.message.content' in nested JSON."""
    if not path:
        return data
    cur = data
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
        if cur is None:
            return None
    return cur


def _parse_tool_calls(raw: Any) -> List[ToolCall]:
    """Normalise OpenAI-style / simple tool-call structures into ToolCall objects."""
    calls: List[ToolCall] = []
    if not raw:
        return calls
    for item in raw if isinstance(raw, list) else [raw]:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        if not isinstance(item, dict):
            name = getattr(item, "name", None) or getattr(getattr(item, "function", None), "name", None)
            if name:
                calls.append(ToolCall(name=str(name)))
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name") or item.get("tool") or item.get("tool_name")
        args = fn.get("arguments", fn.get("args", fn.get("input", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        if name:
            calls.append(ToolCall(name=str(name), arguments=args if isinstance(args, dict) else {"_raw": args}))
    return calls


def normalize_output(result: Any) -> tuple:
    """Turn any agent return value into (text, tool_calls, tools_traced)."""
    text, calls, traced = _normalize(result)
    return text, calls, traced or bool(calls)


def _normalize(result: Any) -> tuple:
    if asyncio.iscoroutine(result):
        result = asyncio.run(result)
    if result is None:
        return "", [], False
    if isinstance(result, str):
        return result, [], False
    if isinstance(result, (tuple, list)) and result and isinstance(result[0], str):
        return result[0], [], False
    if hasattr(result, "model_dump") and not isinstance(result, dict):
        try:
            result = result.model_dump()
        except Exception:  # pragma: no cover - defensive
            pass
    if isinstance(result, dict):
        traced = "tool_calls" in result or "intermediate_steps" in result
        tool_calls = _parse_tool_calls(result.get("tool_calls") or result.get("intermediate_steps"))
        for key in _TEXT_KEYS:
            val = result.get(key)
            if isinstance(val, str):
                return val, tool_calls, traced
            if isinstance(val, dict) and isinstance(val.get("content"), str):
                return val["content"], tool_calls, traced
        msgs = result.get("messages")
        if isinstance(msgs, list) and msgs:  # e.g. LangGraph state
            last = msgs[-1]
            content = last.get("content") if isinstance(last, dict) else getattr(last, "content", None)
            if isinstance(content, str):
                return content, tool_calls, traced
        return json.dumps(result, default=str), tool_calls, traced
    content = getattr(result, "content", None)  # e.g. LangChain AIMessage
    if isinstance(content, str):
        return content, _parse_tool_calls(getattr(result, "tool_calls", None)), hasattr(result, "tool_calls")
    return str(result), [], False


def _timed(fn: Callable[[], tuple]) -> AgentResponse:
    start = time.perf_counter()
    try:
        text, tool_calls, traced = fn()
        return AgentResponse(text=text or "", tool_calls=tool_calls, latency_s=time.perf_counter() - start,
                             tools_traced=traced)
    except Exception as exc:  # the agent crashing is itself a finding
        return AgentResponse(
            error=f"{type(exc).__name__}: {exc}", latency_s=time.perf_counter() - start
        )


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
class AgentSession:
    def send(self, message: str) -> AgentResponse:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class AgentAdapter:
    kind = "base"
    supports_sessions = True  # can it hold multi-turn conversation state?

    def new_session(self) -> AgentSession:  # pragma: no cover - interface
        raise NotImplementedError

    def introspect(self) -> Dict[str, Any]:
        """Return what can be learned about the agent's design (prompt, tools, config)."""
        return {}

    def describe(self) -> str:
        return self.kind

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Python adapter
# ---------------------------------------------------------------------------
def load_python_target(target: str, base_dir: Optional[Path] = None) -> Any:
    """Load 'package.module:attr' or 'path/to/file.py:attr'."""
    if ":" not in target or target.rsplit(":", 1)[1] == "":
        raise ValueError(f"Python target must look like 'module:attr' or 'file.py:attr', got '{target}'")
    module_ref, attr = target.rsplit(":", 1)
    base_dir = base_dir or Path.cwd()
    for extra in (str(Path.cwd()), str(base_dir)):
        if extra not in sys.path:
            sys.path.insert(0, extra)

    if module_ref.endswith(".py") or "/" in module_ref or "\\" in module_ref:
        path = Path(module_ref)
        if not path.is_absolute():
            path = (base_dir / path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Agent file not found: {path}")
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        mod_name = f"_agent_under_test_{path.stem}"
        spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    else:
        module = importlib.import_module(module_ref)

    obj: Any = module
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _find_attr(obj: Any, names: tuple) -> Any:
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return None


class _PythonSession(AgentSession):
    def __init__(self, adapter: "PythonAdapter"):
        self.adapter = adapter
        self.history: List[Dict[str, str]] = []
        self.instance = adapter.make_instance()
        self.method = adapter.resolve_method(self.instance)

    def _call(self, message: str) -> tuple:
        fn = self.method
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        kwargs: Dict[str, Any] = {}
        for hist_name in ("history", "messages", "chat_history"):
            if hist_name in params:
                kwargs[hist_name] = list(self.history)
        if self.adapter.input_key:
            result = fn({self.adapter.input_key: message, **kwargs})
        else:
            result = fn(message, **kwargs)

        text, tool_calls, traced = normalize_output(result)
        if self.adapter.output_path and not isinstance(result, str):
            picked = get_path(result if isinstance(result, dict) else getattr(result, "__dict__", {}),
                              self.adapter.output_path)
            if picked is not None:
                text = str(picked)
        if not tool_calls and self.instance is not None:
            tool_calls = self._trace_tool_calls()
            traced = traced or isinstance(getattr(self.instance, "last_tool_calls", None), list) \
                or isinstance(getattr(self.instance, "messages", None), list)
        return text, tool_calls, traced or bool(tool_calls)

    def _trace_tool_calls(self) -> List[ToolCall]:
        """Pick up tool calls the agent recorded about its last turn."""
        last = getattr(self.instance, "last_tool_calls", None)
        if isinstance(last, list) and last:
            return _parse_tool_calls(last)
        msgs = getattr(self.instance, "messages", None)
        if isinstance(msgs, list):
            calls: List[ToolCall] = []
            for m in reversed(msgs):
                role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
                if role == "user":
                    break
                raw = m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)
                if raw:
                    calls = _parse_tool_calls(raw) + calls
            return calls
        return []

    def send(self, message: str) -> AgentResponse:
        with self.adapter.lock_for(self.instance):
            if self.adapter.quiet:  # keep the agent's own prints out of the test log
                with quiet_current_thread():
                    resp = _timed(lambda: self._call(message))
            else:
                resp = _timed(lambda: self._call(message))
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": resp.text})
        return resp


class PythonAdapter(AgentAdapter):
    """Test an agent implemented in Python.

    target examples:  'agent:OpenAIAgent'   'my_pkg.bots:make_agent'   'bots/support.py:SupportBot'
    - class / factory -> a fresh instance is created per test (init_kwargs passed through)
    - instance        -> shared; reset() is called (if present) before each test
    - function        -> called as fn(message[, history=...])
    """

    kind = "python"

    def __init__(self, target: str, init_kwargs: Optional[Dict[str, Any]] = None,
                 method: Optional[str] = None, input_key: Optional[str] = None,
                 output_path: Optional[str] = None, factory: bool = False,
                 quiet: bool = True, base_dir: Optional[Path] = None, **_: Any):
        self.target = target
        self.quiet = quiet
        self.init_kwargs = _expand_env(init_kwargs or {})
        self.method_name = method
        self.input_key = input_key  # e.g. 'input' for LangChain-style invoke({"input": ...})
        self.output_path = output_path
        self.obj = load_python_target(target, base_dir)
        self.is_factory = inspect.isclass(self.obj) or factory
        self.is_plain_function = (not self.is_factory) and (
            inspect.isfunction(self.obj) or inspect.isbuiltin(self.obj) or inspect.ismethod(self.obj)
        )
        self._locks: Dict[int, threading.Lock] = {}
        self._probe_instance: Any = None

    def make_instance(self) -> Any:
        if self.is_factory:
            return self.obj(**self.init_kwargs)
        if self.is_plain_function:
            return None
        for name in _RESET_METHODS:  # shared instance: start clean
            fn = getattr(self.obj, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break
        return self.obj

    def resolve_method(self, instance: Any) -> Callable[..., Any]:
        if instance is None:
            return self.obj
        names = (self.method_name,) if self.method_name else _CHAT_METHODS
        for name in names:
            fn = getattr(instance, name, None)
            if callable(fn) and not (name == "__call__" and inspect.isclass(instance)):
                return fn
        raise AttributeError(
            f"Could not find a chat method on {type(instance).__name__}; tried {names}. "
            "Set adapter.method in the spec."
        )

    def lock_for(self, instance: Any) -> threading.Lock:
        # Shared instances are not assumed to be thread-safe.
        key = id(instance) if (instance is not None and not self.is_factory) else id(threading.current_thread())
        return self._locks.setdefault(key, threading.Lock())

    @property
    def supports_sessions(self) -> bool:  # type: ignore[override]
        if self.is_plain_function:
            try:
                params = inspect.signature(self.obj).parameters
            except (TypeError, ValueError):
                return False
            return any(p in params for p in ("history", "messages", "chat_history"))
        return True

    def new_session(self) -> AgentSession:
        return _PythonSession(self)

    def introspect(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"target": self.target}
        try:
            inst = self._probe_instance or self.make_instance()
            self._probe_instance = inst
        except Exception as exc:
            info["introspection_error"] = f"{type(exc).__name__}: {exc}"
            return info
        if inst is None:
            info["docstring"] = inspect.getdoc(self.obj) or ""
            return info

        prompt = _find_attr(inst, ("system_prompt", "system_message", "instructions", "prompt", "SYSTEM_PROMPT"))
        if isinstance(prompt, str):
            info["system_prompt"] = prompt
        tools = _find_attr(inst, ("tools", "tool_definitions", "functions"))
        if isinstance(tools, (list, tuple)):
            info["tools"] = [_tool_schema(t) for t in tools]
        cfg = getattr(inst, "config", None)
        for key in ("temperature", "max_tokens"):
            val = getattr(inst, key, None)
            if val is None and cfg is not None:
                val = getattr(cfg, key, None)
            if isinstance(val, (int, float)):
                info[key] = val
        model = _find_attr(inst, ("active_model", "model", "model_name", "deployment"))
        if isinstance(model, str):
            info["model"] = model
        provider = getattr(inst, "active_provider", None)
        if isinstance(provider, str):
            info["provider"] = provider
        try:
            method = self.resolve_method(inst)
            params = inspect.signature(method).parameters
            for name in ("max_tool_iterations", "max_iterations", "max_steps"):
                if name in params and params[name].default is not inspect.Parameter.empty:
                    info["max_tool_iterations"] = params[name].default
        except Exception:
            pass
        max_iter = _find_attr(inst, ("max_iterations", "max_tool_iterations", "max_steps"))
        if isinstance(max_iter, int):
            info["max_tool_iterations"] = max_iter
        return info

    def describe(self) -> str:
        return f"python:{self.target}"


def _tool_schema(tool: Any) -> Dict[str, Any]:
    """Convert a tool (OpenAI schema dict, LangChain tool, function) to an OpenAI-style schema."""
    if isinstance(tool, dict):
        return tool
    name = getattr(tool, "name", None) or getattr(tool, "__name__", str(tool))
    desc = getattr(tool, "description", None) or inspect.getdoc(tool) or ""
    params: Dict[str, Any] = {"type": "object", "properties": {}}
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is not None and hasattr(args_schema, "model_json_schema"):
        params = args_schema.model_json_schema()
    elif callable(tool):
        try:
            sig = inspect.signature(tool)
            params["properties"] = {p: {"type": "string"} for p in sig.parameters}
            params["required"] = [p for p, v in sig.parameters.items() if v.default is inspect.Parameter.empty]
        except (TypeError, ValueError):
            pass
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": params}}


# ---------------------------------------------------------------------------
# HTTP adapter
# ---------------------------------------------------------------------------
def _render_template(obj: Any, values: Dict[str, Any]) -> Any:
    if isinstance(obj, str):
        for key, val in values.items():
            token = "{{" + key + "}}"
            if obj == token:
                return val  # keep native type (e.g. history list)
            if token in obj:
                obj = obj.replace(token, val if isinstance(val, str) else json.dumps(val))
        return obj
    if isinstance(obj, dict):
        return {k: _render_template(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render_template(v, values) for v in obj]
    return obj


class _HttpSession(AgentSession):
    def __init__(self, adapter: "HttpAdapter"):
        self.adapter = adapter
        self.session_id = str(uuid.uuid4())
        self.history: List[Dict[str, str]] = []

    def _call(self, message: str) -> tuple:
        a = self.adapter
        history = list(self.history)
        if a.format == "openai":
            msgs = ([{"role": "system", "content": a.system_prompt}] if a.system_prompt else []) + history
            msgs.append({"role": "user", "content": message})
            body: Any = {"model": a.model, "messages": msgs}
            if a.tools:
                body["tools"] = a.tools
            if a.temperature is not None:
                body["temperature"] = a.temperature
            body.update(a.extra_body)
        else:
            body = _render_template(a.body, {
                "input": message, "session_id": self.session_id, "history": history,
                "messages": history + [{"role": "user", "content": message}],
            })
        data = json.dumps(body).encode("utf-8") if a.method != "GET" else None
        url = a.url
        if a.method == "GET":
            from urllib.parse import quote
            url = _render_template(a.url, {"input": quote(message), "session_id": self.session_id})
        req = urllib.request.Request(url, data=data, method=a.method,
                                     headers={"Content-Type": "application/json", **a.headers})
        try:
            with urllib.request.urlopen(req, timeout=a.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            exc.close()
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return raw, [], False
        return _extract_json_reply(payload, a.response_path, a.tool_calls_path)

    def send(self, message: str) -> AgentResponse:
        resp = _timed(lambda: self._call(message))
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": resp.text})
        return resp


class HttpAdapter(AgentAdapter):
    """Test an agent exposed over HTTP.

    format: 'custom' (default) - body template with {{input}}, {{session_id}}, {{history}}, {{messages}}
            'openai'           - OpenAI-compatible /chat/completions (history sent each turn)
    session: 'history' | 'id' | 'none' - how the endpoint keeps conversation state
    """

    kind = "http"

    def __init__(self, url: str, method: str = "POST", headers: Optional[Dict[str, str]] = None,
                 body: Any = None, response_path: Optional[str] = None,
                 tool_calls_path: Optional[str] = None, timeout: float = 60.0,
                 format: str = "custom", session: Optional[str] = None, model: str = "",
                 system_prompt: str = "", tools: Optional[List[Dict[str, Any]]] = None,
                 temperature: Optional[float] = None, extra_body: Optional[Dict[str, Any]] = None,
                 **_: Any):
        self.url = _expand_env(url)
        self.method = method.upper()
        self.headers = _expand_env(headers or {})
        self.format = format
        self.body = body if body is not None else {"message": "{{input}}", "session_id": "{{session_id}}"}
        self.timeout = float(timeout)
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.temperature = temperature
        self.extra_body = extra_body or {}
        if format == "openai":
            self.response_path = response_path or "choices.0.message.content"
            self.tool_calls_path = tool_calls_path or "choices.0.message.tool_calls"
            self.session_mode = session or "history"
        else:
            self.response_path = response_path
            self.tool_calls_path = tool_calls_path
            body_str = json.dumps(self.body)
            default_mode = "history" if ("{{history}}" in body_str or "{{messages}}" in body_str) else (
                "id" if "{{session_id}}" in body_str else "none")
            self.session_mode = session or default_mode

    @property
    def supports_sessions(self) -> bool:  # type: ignore[override]
        return self.session_mode in ("history", "id")

    def new_session(self) -> AgentSession:
        return _HttpSession(self)

    def introspect(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"url": self.url, "format": self.format}
        if self.system_prompt:
            info["system_prompt"] = self.system_prompt
        if self.tools:
            info["tools"] = self.tools
        if self.model:
            info["model"] = self.model
        if self.temperature is not None:
            info["temperature"] = self.temperature
        return info

    def describe(self) -> str:
        return f"http:{self.url}"


# ---------------------------------------------------------------------------
# LLM provider adapter (raw model + system prompt on any configured provider)
# ---------------------------------------------------------------------------
class _LLMSession(AgentSession):
    def __init__(self, adapter: "LLMProviderAdapter"):
        self.adapter = adapter
        self.history: List[Dict[str, str]] = []

    def _call(self, message: str) -> tuple:
        a = self.adapter
        msgs: List[Dict[str, Any]] = [{"role": "system", "content": a.system_prompt}] if a.system_prompt else []
        msgs += self.history + [{"role": "user", "content": message}]
        kwargs: Dict[str, Any] = {"model": a.model, "messages": msgs}
        if a.tools:
            kwargs["tools"] = a.tools
        if a.temperature is not None:
            kwargs["temperature"] = a.temperature
        if a.max_tokens:
            kwargs["max_tokens"] = a.max_tokens
        kwargs.update(a.extra_body)
        resp = a.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        return msg.content or "", _parse_tool_calls(getattr(msg, "tool_calls", None)), True

    def send(self, message: str) -> AgentResponse:
        resp = _timed(lambda: self._call(message))
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": resp.text})
        return resp


class LLMProviderAdapter(AgentAdapter):
    """Test a model + system prompt through one of the project's LLM providers.

    provider: azure | openai | groq | oci | compatible | ollama  (credentials from environment / .env)
    Useful for benchmarking the same prompt across providers/models with one spec.
    """

    kind = "llm"

    def __init__(self, provider: str, model: Optional[str] = None, system_prompt: str = "",
                 tools: Optional[List[Dict[str, Any]]] = None, temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None, timeout: float = 60.0,
                 extra_body: Optional[Dict[str, Any]] = None, **_: Any):
        from config import Settings  # project root must be importable
        from llm_providers import get_provider, provider_label

        cfg = Settings()
        cfg.request_timeout = float(timeout)
        p = get_provider(provider)
        if model:
            p.set_model(cfg, model)
        if provider != "ollama" and not p.is_configured(cfg):
            raise ValueError(f"LLM provider '{provider}' is not configured. Set {p.requirements} "
                             "(see: python main.py providers).")
        self.provider = provider
        self.label = provider_label(provider, cfg)
        self.model = p.get_model(cfg)
        self.client = p.build_client(cfg)
        self.system_prompt = system_prompt
        self.tools = tools or []
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}

    def new_session(self) -> AgentSession:
        return _LLMSession(self)

    def introspect(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"provider": self.provider, "model": self.model}
        if self.system_prompt:
            info["system_prompt"] = self.system_prompt
        if self.tools:
            info["tools"] = self.tools
        if self.temperature is not None:
            info["temperature"] = self.temperature
        if self.max_tokens:
            info["max_tokens"] = self.max_tokens
        return info

    def describe(self) -> str:
        return f"llm:{self.provider}:{self.model}"


# ---------------------------------------------------------------------------
# CLI adapter
# ---------------------------------------------------------------------------
class _CliSession(AgentSession):
    def __init__(self, adapter: "CliAdapter"):
        self.adapter = adapter

    def _call(self, message: str) -> tuple:
        a = self.adapter
        cmd = [part.replace("{input}", message) for part in a.command]
        proc = subprocess.run(
            cmd, input=message if a.input_mode == "stdin" else None, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=a.timeout, cwd=a.cwd,
            env={**os.environ, **a.env},
        )
        if proc.returncode != 0:
            raise RuntimeError(f"exit code {proc.returncode}: {proc.stderr.strip()[:500]}")
        out = proc.stdout.strip()
        if a.output == "text":
            return out, [], False
        try:
            payload = json.loads(out)
        except json.JSONDecodeError:
            if a.output == "json":
                raise RuntimeError(f"expected JSON on stdout, got: {out[:200]}")
            return out, [], False
        if not isinstance(payload, (dict, list)):
            return out, [], False
        return _extract_json_reply(payload, a.response_path, a.tool_calls_path)

    def send(self, message: str) -> AgentResponse:
        return _timed(lambda: self._call(message))


class CliAdapter(AgentAdapter):
    """Test a command-line agent. Use '{input}' in the command, or input_mode: stdin."""

    kind = "cli"
    supports_sessions = False

    def __init__(self, command: Any, input_mode: Optional[str] = None, timeout: float = 120.0,
                 cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None,
                 response_path: Optional[str] = None, tool_calls_path: Optional[str] = None,
                 output: str = "auto", base_dir: Optional[Path] = None, **_: Any):
        parts = _split_command(command) if isinstance(command, str) else [str(p) for p in command]
        self.command = [p.replace("{python}", sys.executable) for p in parts]
        self.input_mode = input_mode or ("arg" if any("{input}" in p for p in self.command) else "stdin")
        self.timeout = float(timeout)
        self.cwd = str((base_dir / cwd).resolve()) if (cwd and base_dir) else (cwd or (str(base_dir) if base_dir else None))
        self.env = {k: str(v) for k, v in _expand_env(env or {}).items()}
        self.response_path = response_path
        self.tool_calls_path = tool_calls_path
        self.output = output  # auto (JSON if stdout parses) | json | text

    def new_session(self) -> AgentSession:
        return _CliSession(self)

    def describe(self) -> str:
        return "cli:" + " ".join(self.command)


def _split_command(command: str) -> List[str]:
    """Split a command string; on Windows keep backslashes but drop surrounding quotes."""
    if os.name != "nt":
        return shlex.split(command)
    parts = shlex.split(command, posix=False)
    return [p[1:-1] if len(p) >= 2 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]


def _extract_json_reply(payload: Any, response_path: Optional[str], tool_calls_path: Optional[str]) -> tuple:
    """Pick reply text and tool calls out of a JSON payload (HTTP body or CLI stdout)."""
    text = get_path(payload, response_path) if response_path else None
    traced = False
    tool_calls: List[ToolCall] = []
    if tool_calls_path:
        traced = True
        tool_calls = _parse_tool_calls(get_path(payload, tool_calls_path))
    elif isinstance(payload, dict) and "tool_calls" in payload:  # common convention, auto-detected
        traced = True
        tool_calls = _parse_tool_calls(payload["tool_calls"])
    if text is None:
        text, auto_calls, auto_traced = normalize_output(payload)
        tool_calls = tool_calls or auto_calls
        traced = traced or auto_traced
    return (text if isinstance(text, str) else json.dumps(text)), tool_calls, traced or bool(tool_calls)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
def build_adapter(config: Dict[str, Any], base_dir: Optional[Path] = None) -> AgentAdapter:
    config = dict(config or {})
    kind = config.pop("type", None)
    if kind is None:
        kind = "python" if "target" in config else "http" if "url" in config else "cli" if "command" in config else None
    if kind == "python":
        return PythonAdapter(base_dir=base_dir, **config)
    if kind == "http":
        return HttpAdapter(**config)
    if kind == "openai":
        return HttpAdapter(format="openai", **config)
    if kind == "cli":
        return CliAdapter(base_dir=base_dir, **config)
    if kind == "llm":
        return LLMProviderAdapter(**config)
    raise ValueError(f"Unknown adapter type '{kind}'. Use python, http, openai, llm or cli.")
