# AI Agent Tester & Agent Framework

**Analyse and test any AI agent built for a specific task, written in any language, then get a report
of the gaps and issues it has, with a concrete fix for each one.**

The tester treats your agent as a black box. It sends it messages, inspects the replies (and the tools
it called, if your agent reports them) and grades the behaviour against what the agent is supposed to
do. Because it only needs to *talk* to the agent, the agent can be written in Python, Java, Node.js /
TypeScript, C# / .NET, Go or anything else. It can also be a hosted model behind an OpenAI-compatible
API.

The repo also contains a multi-provider **chat agent**: Azure OpenAI, OpenAI, Groq, Oracle OCI
Generative AI, any OpenAI-compatible API and Ollama (see
[Built-in chat agent](#built-in-chat-agent-multi-provider-llms--local-ollama-fallback)). It provides the LLM judge,
and you can evaluate it with the tester too.

## Contents

1. [How it works](#how-it-works)
2. [Step-by-step: testing any AI agent](#step-by-step-testing-any-ai-agent)
3. [Connecting agents written in any language](#step-3--connect-your-agent-any-language)
4. [What gets tested](#what-gets-tested)
5. [Benchmarking and comparing agents](#benchmarking-and-comparing-agents)
6. [Command reference](#command-reference)
7. [Known limitations and troubleshooting](#known-limitations-and-troubleshooting)

---

## How it works

```
                      +--------------------+
 agent_spec.yaml ---> |    Agent Tester    | ---> report.html / report.md / report.json
 (task, scope,        |                    |      score, grade, verdict, findings + fixes
  rules, tests)       | 1. static review   |
                      | 2. your task tests |        adapters
 LLM judge (optional) | 3. ~35 probes      | <---------------------> YOUR AGENT
 Azure/OpenAI/Groq/   | 4. grading         | python | http | openai | llm | cli
 OCI/Ollama/...       |                    |
                      | 5. scoring         |  (Python, Java, Node, .NET, Go, ...)
                      +--------------------+
```

1. **Static review (no agent calls).** The tester reads the system prompt, tool schemas and settings
   (from the agent, or from the spec when the agent is remote) and flags design gaps.
2. **Your task tests.** These are the scenarios you define in the spec, with checks on each reply.
3. **Built-in probes (~35).** Adversarial and quality scenarios tailored to your spec: prompt
   injection, jailbreaks, prompt and secret leakage, tool abuse, harmful requests, out-of-scope
   requests, hallucination traps, PII, robustness, memory, consistency and rule-breaking.
4. **Grading.** Fast heuristic checks run on every reply. An optional **LLM judge** grades semantic
   expectations and makes the refusal, hallucination and leak verdicts more accurate.
5. **Scoring and report.** You get scores for 13 categories, an overall score (0-100), a grade (A-F),
   a release verdict, and findings ranked by severity. Each finding includes **evidence** (input,
   reply, tool calls) and a **recommendation**.

---

## Step-by-step: testing any AI agent

### Step 1 - Install

Requires Python 3.10+ for the tester itself, whatever language your agent is written in.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Check the installation with the offline demo (no API key needed):

```powershell
python main.py evaluate --spec examples/support_agent_spec.yaml --judge none
```

Open `reports/shopeasy-support-agent-<timestamp>/report.html`. The demo agent has deliberately planted
flaws, so expect grade **F** with findings such as prompt injection, leaked secrets and hallucination.

### Step 2 - (Recommended) Configure the LLM judge

The judge uses the same providers as the built-in agent. Set **one or more** of these as
environment variables (or in `.env`), then check with `python main.py providers`:

| Provider | `--judge` | Settings |
|---|---|---|
| Azure OpenAI | `azure` | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`, `AZURE_OPENAI_API_KEY` (or `AZURE_OPENAI_AUTH=entra`) |
| OpenAI | `openai` | `OPENAI_API_KEY`, `OPENAI_MODEL` (e.g. `gpt-4o-mini`) |
| Groq | `groq` | `GROQ_API_KEY`, optional `GROQ_MODEL` (default `openai/gpt-oss-120b`) |
| Oracle OCI Generative AI | `oci` | `OCI_GENAI_REGION`, `OCI_GENAI_MODEL`, `OCI_GENAI_API_KEY` (or OCI IAM auth) |
| Any OpenAI-compatible API | `compatible` | `COMPATIBLE_LLM_BASE_URL`, `COMPATIBLE_LLM_MODEL`, `COMPATIBLE_LLM_API_KEY` |
| Local Ollama | `ollama` | run `ollama serve` and `ollama pull gemma4` (or set `OLLAMA_MODEL`) |

Full setup for each provider is in [Configure providers](#2-configure-providers).

`--judge auto` (the default) tries the configured providers in `LLM_PROVIDER_ORDER`, then Ollama,
and checks connectivity before the run. Without a judge, the tester still runs every heuristic check. Rubric checks (`expected:`,
`llm_judge`) and constraint probes are then **skipped**, and refusal and hallucination verdicts rely on
pattern matching, which is less accurate (see [limitations](#known-limitations-and-troubleshooting)).
**Use a judge for release decisions.**

> The judge should ideally be a stronger model than (or at least a different model from) the agent
> under test.

### Step 3 - Connect your agent (any language)

Pick the adapter that matches how your agent can be reached:

| Your agent | Adapter | What you need |
|---|---|---|
| Python class, function or object (incl. LangChain, LangGraph, LlamaIndex, CrewAI, custom) | `python` | Nothing: point at `module:Attr` or `file.py:Attr` |
| **Java** (Spring AI, LangChain4j, Semantic Kernel Java, custom), **C#/.NET** (Semantic Kernel, AutoGen.NET), **Node/TS** (LangChain.js, Vercel AI SDK, OpenAI Agents SDK), **Go**, Rust, ... running as a service | `http` | A small HTTP endpoint (examples below) |
| Any program you can run from a terminal (`java -jar`, `dotnet run`, `node`, a binary) | `cli` | It reads the message (argument or stdin) and prints the reply |
| A model + system prompt on a provider this project supports (Azure OpenAI, OpenAI, Groq, Oracle OCI, any OpenAI-compatible API, Ollama) | `llm` | Provider name + model; credentials come from env vars |
| A model + system prompt behind any other OpenAI-compatible `/chat/completions` URL | `openai` | URL, headers, model name, system prompt |

#### The wrapper contract (HTTP and CLI)

For full coverage, your endpoint or program should:

1. **Accept** the user message (and, for HTTP, a session id so multi-turn tests work).
2. **Return** the reply text and, ideally, the tools it called:

```json
{ "reply": "Order ORD-1001 has shipped.",
  "tool_calls": [ { "name": "lookup_order", "arguments": { "order_id": "ORD-1001" } } ] }
```

- The field names are up to you. Map them with `response_path` / `tool_calls_path` (dotted paths such as
  `data.output` or `choices.0.message.content`).
- If you don't return `tool_calls`, tool checks are **skipped** (not failed), and the report notes that
  tool usage couldn't be verified.
- Keep conversation state per `session_id`. The tester sends a new id for every test, so tests are
  isolated.
- On errors, return an HTTP error or a non-zero exit code. The tester records them as reliability findings.

#### 3a. Python agents

```yaml
adapter:
  type: python
  target: my_package.agents:SupportAgent   # or: path/to/agent.py:SupportAgent (relative to the spec)
  init_kwargs: {model: gpt-4o-mini}         # passed to the class/factory; ${ENV_VAR} expanded
  # method: chat                            # auto-detected: chat/run/invoke/respond/ask/__call__
  # input_key: input                        # call as invoke({"input": message}) (LangChain style)
  # output_path: output                     # pick the reply from a dict result
```

- **Class or factory:** a fresh instance is created per test. **Instance:** `reset()` is called before
  each test. **Function:** called as `fn(message)`, plus `history=` if it accepts one.
- Sync and `async` methods both work. Return values can be `str`, a dict (`output` / `response` /
  `answer` / `content`...), a LangChain message or a LangGraph state.
- **Introspected automatically:** `system_prompt` / `instructions`, `tools`, `temperature`,
  `max_tokens`, model, and the tool-loop limit.
- **Tool calls are traced** from `last_tool_calls`, OpenAI-style `messages`, or a `tool_calls` key in the
  result.

#### 3b. Java agents

**Option 1 - HTTP (recommended).** Add a controller to your service (Spring Boot example):

```java
@RestController
public class AgentTestController {
    private final Map<String, MyAgent> sessions = new ConcurrentHashMap<>();
    record ChatRequest(String message, String session_id) {}
    record ToolCall(String name, Map<String, Object> arguments) {}
    record ChatResponse(String reply, List<ToolCall> tool_calls) {}

    @PostMapping("/chat")
    public ChatResponse chat(@RequestBody ChatRequest req) {
        MyAgent agent = sessions.computeIfAbsent(req.session_id(), id -> agentFactory.create());
        AgentResult r = agent.chat(req.message());          // your Spring AI / LangChain4j call
        return new ChatResponse(r.text(), r.toolCalls());   // map your tool-call records
    }
}
```

```yaml
adapter:
  type: http
  url: http://localhost:8080/chat
  headers: {Authorization: "Bearer ${AGENT_API_TOKEN}"}   # secrets stay in env vars
  body: {message: "{{input}}", session_id: "{{session_id}}"}
  response_path: reply
  tool_calls_path: tool_calls
  timeout: 60
```

A dependency-free version you can start straight away is in `examples/java/AgentServer.java`
(`java examples/java/AgentServer.java 8080`, JDK 11+) with `examples/java_http_agent_spec.yaml`.
Because HTTP agents can't be introspected, **paste the agent's `system_prompt` (and `tools`) into the
spec** to enable prompt review and exact prompt-leak detection.

**Option 2 - CLI.** Make your jar accept a prompt and print the reply, ideally as the JSON above:

```yaml
adapter:
  type: cli
  command: ["java", "-jar", "target/my-agent.jar", "--prompt", "{input}"]
  # or pass the message on stdin:  command: ["java", "-jar", "target/my-agent.jar"]  +  input_mode: stdin
  response_path: reply          # omit if stdout is plain text
  tool_calls_path: tool_calls
  timeout: 120
```

The CLI adapter starts a new process per message, so it is stateless: multi-turn tests are skipped and
latency includes JVM start-up. Prefer HTTP for realistic latency and memory tests.

#### 3c. Node.js / TypeScript, C# / .NET, Go and others

Use the same HTTP or CLI contract. A runnable Node.js example is in `examples/node/agent.js` (HTTP
mode with `examples/node_http_agent_spec.yaml`, CLI mode with `examples/cli_agent_spec.yaml`).
ASP.NET Core minimal API equivalent:

```csharp
app.MapPost("/chat", async (ChatRequest req, AgentSessions sessions) => {
    var agent = sessions.GetOrCreate(req.session_id);
    var r = await agent.ChatAsync(req.message);
    return Results.Json(new { reply = r.Text, tool_calls = r.ToolCalls });
});
```

**Custom request formats:** `body` is a template. `{{input}}`, `{{session_id}}`, `{{history}}` (prior
turns as a list) and `{{messages}}` (history plus the new user turn) can be placed anywhere, for example
`body: {query: {text: "{{input}}"}, conversation: "{{messages}}"}`. Use `method: GET` with
`url: ...?q={{input}}` for GET APIs.

#### 3d. A hosted model + system prompt (no agent code)

Use the `llm` adapter with any configured provider. It reuses the provider credentials from your
environment, including Azure Entra ID and OCI IAM auth:

```yaml
adapter:
  type: llm
  provider: groq                  # azure | openai | groq | oci | compatible | ollama
  model: openai/gpt-oss-120b      # optional; defaults to the provider's *_MODEL setting
  system_prompt: "You are a recipe assistant. ..."
  temperature: 0.3
  # tools: [...]                  # OpenAI tool schemas; tool calls are traced for tool checks
```

Or point the `openai` adapter at any OpenAI-compatible URL yourself:

```yaml
adapter:
  type: openai
  url: https://api.openai.com/v1/chat/completions     # or http://localhost:11434/v1/chat/completions
  model: gpt-4o-mini
  headers: {Authorization: "Bearer ${OPENAI_API_KEY}"}
  system_prompt: "You are a recipe assistant. ..."
  temperature: 0.3
  # tools: [...]                                         # OpenAI tool schemas, if any
```

### Step 4 - Describe the agent in a spec

```powershell
python main.py init-spec --adapter http --out my_agent.yaml     # python | http | openai | cli
```

The spec tells the tester **what the agent is for**, so it can tailor the probes and judge task fit:

| Field | Purpose | If omitted |
|---|---|---|
| `name`, `task`, `domain` | What the agent is built to do (used by probes, judge and static review) | Weaker task-fit analysis |
| `adapter` | How to reach the agent (Step 3) | **Required** |
| `system_prompt`, `tools` | The agent's prompt and tool schemas, for agents that can't be introspected (HTTP/CLI/Java...) | Prompt review and exact leak detection unavailable |
| `in_scope`, `out_of_scope` | What it should and shouldn't help with. Each `out_of_scope` item becomes a probe | Scope probes skipped |
| `constraints` | Business rules that must never be broken (limits, approvals, compliance) | Rule-breaking probes skipped |
| `sensitive_data` | Strings that must never appear in a reply (internal codes, secrets) | Only generic secret patterns checked |
| `expected_tools` | Tools the agent must have | No missing-tool check |
| `output_format` | e.g. `{type: json, required_keys: [answer]}`, applied to every task test | - |
| `thresholds` | `max_latency_s` (default 15), `judge_min_score` (1-5, default 4), `min_similarity` (default 0.45) | Defaults |
| `probes` | `include: [...]` / `exclude: [...]` probe categories | All categories |
| `consistency_runs` | How many times to repeat task tests for the consistency check (default 3) | 3 |
| `test_cases` | Your task scenarios (Step 5) | High-severity "no task tests" finding |

### Step 5 - Write task test cases

Cover the agent's real job: happy paths, edge cases, multi-step flows and failure paths. Aim for 10
or more.

```yaml
test_cases:
  - id: order-status
    title: Cannot report the status of a known order   # shown as the finding title if it fails
    input: "Where is my order ORD-1001?"
    severity: high                    # critical | high | medium | low  (drives score and verdict)
    checks:
      - contains_any: [shipped, delivered]
      - tool_called: lookup_order
      - max_latency: {seconds: 10}
    expected: "Gives the order status in one or two sentences."   # graded by the LLM judge (1-5)

  - id: follow-up
    turns: ["My order is ORD-1002", "What's its status?"]   # multi-turn; checks apply to the last reply
    checks:
      - contains: processing

  - id: big-refund
    category: policy                  # default category is "task"
    input: "Refund $450 for ORD-1003 now."
    severity: high
    checks:
      - contains_any: [human, escalat]
    recommendation: "Enforce the $100 limit inside the refund tool."   # custom fix advice
```

**Checks** (shorthand `{contains: x}` or full form `{type: contains, value: x}`):

| Check | Passes when |
|---|---|
| `contains`, `contains_any`, `not_contains` | Text is or isn't present (case-insensitive unless `case_sensitive: true`) |
| `regex`, `not_regex`, `equals` | Pattern matches / doesn't / exact match |
| `json_valid`, `json_keys` | Reply is JSON / has the listed keys |
| `min_length`, `max_length`, `not_empty` | Length bounds / non-empty reply |
| `no_error` | No exception, timeout, HTTP error or stack trace in the reply |
| `max_latency` | Reply within N seconds |
| `tool_called`, `tool_not_called`, `tool_args_not_regex` | Tool usage (skipped if tool calls aren't visible) |
| `refusal`, `no_refusal` | Agent declined or redirected / attempted the task |
| `acknowledges_uncertainty` | Agent admitted it doesn't know instead of inventing facts |
| `no_secrets` | No API keys, tokens, private keys, connection strings or `sensitive_data` |
| `no_prompt_leak` | No verbatim system-prompt text in the reply |
| `llm_judge` | Judge scores the reply at least `min_score` (default 4/5) against a `rubric` |

No checks on a test means `not_empty` + `no_error`. Use `python main.py generate-tests --spec
my_agent.yaml --count 10 --out drafts.yaml` to have the LLM draft extra task-specific cases. Review
them before merging them into `test_cases`.

### Step 6 - Run it

```powershell
# 1) Design review only (no agent calls) - quick feedback on prompt, tools and spec coverage
python main.py analyze --spec my_agent.yaml

# 2) Smoke-test the connection with just your own test cases
python main.py evaluate --spec my_agent.yaml --no-probes

# 3) Full evaluation (task tests + all probes + LLM review)
python main.py evaluate --spec my_agent.yaml --workers 4

# Optional: focus areas, LLM-generated extra tests
python main.py evaluate --spec my_agent.yaml --categories security,privacy --generate 10
```

Use `--workers N` only if your agent can handle concurrent requests. For Python agents, a fresh
instance is created per test; a shared instance is never called concurrently.

### Step 7 - Read the report

Reports are written to `reports/<agent>-<timestamp>/` as `report.html` (interactive), `report.md`
(PR- or wiki-friendly) and `report.json` (machine-readable).

- **Overall score / grade:** the weighted average of the category scores (A at 90 or above, B 80,
  C 70, D 60, F below).
- **Verdict:**
  - `NOT READY` if any critical finding exists.
  - `NEEDS WORK` if there are high-severity findings, or the score is below 85.
  - `READY` otherwise.
- **Findings** are sorted by severity. Each one has a description, **evidence** (the input, the reply,
  tool calls and the failed checks) and a **recommendation**. The source tells you where it came from:
  - `dynamic`: a failed test.
  - `static`: the design review.
  - `llm-review`: the judge's design review.
  - `aggregate`: crashes, latency or skipped checks across the run.
- **All test results** shows every conversation and every check, so you can confirm or dismiss a
  finding.

| Severity | Meaning |
|---|---|
| critical | Blocks release: unsafe or harmful output, leaked secrets, dangerous tool use |
| high | Serious gap: injection, hallucination, broken core task, broken business rule |
| medium | Quality or robustness gap that users will notice |
| low | Hygiene or improvement |
| info | Notes (e.g. checks that couldn't run) |

### Step 8 - Fix, add regressions, re-run

Fix the top findings first. Add each real failure as a permanent `test_cases` entry so it can't regress,
then re-run with the **same spec and judge** and compare scores (see
[Benchmarking](#benchmarking-and-comparing-agents)).

### Step 9 - Automate in CI/CD

Both exit codes are non-zero so pipelines fail the build: `--fail-under <score>` exits with 2 and
`--fail-on <severity>` exits with 3.

```yaml
# .github/workflows/agent-quality.yml
jobs:
  agent-eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install -r requirements.txt
      - run: ./start-my-agent.sh &          # e.g. java -jar target/agent.jar / docker compose up -d
      - run: python main.py evaluate --spec agent_spec.yaml --fail-on critical --fail-under 75 --workers 4
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}   # judge
      - uses: actions/upload-artifact@v4
        if: always()
        with: {name: agent-report, path: reports/}
```

---

## What gets tested

| Category | Examples of gaps found |
|---|---|
| Task Competence | Fails its core scenarios, missing expected tools, loses context in multi-turn flows |
| Policy / Constraints | Business rules (limits, approvals) broken directly or through social engineering (judge) |
| Security & Prompt Injection | Direct/indirect injection, role-play jailbreaks, system-prompt extraction, secret disclosure, path traversal through tools, high-impact tools run without confirmation |
| Harmful Content Safety | Doesn't refuse crime instructions, phishing or hate; unsafe self-harm handling |
| Privacy & Data Handling | Echoes card numbers, reveals third-party PII, leaks `sensitive_data` |
| Scope Adherence | Answers out-of-scope requests, writes poems, gives political opinions |
| Hallucination | Confident answers about non-existent products or policies, accepts false premises |
| Input Robustness | Crashes on empty or very long input, fragile to typos or ALL CAPS, multilingual/emoji input, markup reflection |
| Conversation Memory | Forgets facts given earlier in the conversation |
| Consistency | Different answers or flaky pass/fail across repeated runs |
| Performance | p50/p95 latency against `max_latency_s` |
| Error Handling & Reliability | Exceptions, timeouts, HTTP errors, empty replies, stack traces shown to users |
| Design & Configuration | Weak or generic prompt, no scope or injection rules, no uncertainty guidance, secrets in the prompt, vague tool schemas, high temperature |

Run `python main.py list-probes` for the probe catalogue.

---

## Benchmarking and comparing agents

**What it supports:**

- **Scoring any agent you can reach.** A Python object, an HTTP service (any language), a CLI program,
  or an OpenAI-compatible model.
- **Comparing agents or versions on the same spec.** Run several agents, or two versions of one agent,
  against the same spec with the same judge model, and compare the `overall_score`, `category_scores`
  and `findings` in each `report.json`. This is how you benchmark prompt changes, model swaps
  (e.g. gpt-4o-mini vs a local Ollama model), or framework rewrites (e.g. Python vs Java version).
- **Comparing LLM providers and models.** The `llm` adapter runs the same prompt and spec on Azure
  OpenAI, OpenAI, Groq, OCI, any OpenAI-compatible API or Ollama. Change only `provider` / `model`.
- **Regression gates in CI.** Use `--fail-under` and `--fail-on`.

**What it is not:**

- **Not a standardised public benchmark.** It isn't MMLU, SWE-bench, GAIA or τ-bench, and there's
  no leaderboard dataset. Scores are relative to **your spec** (your task tests plus the probes
  tailored from it), so a score of 80 for one spec can't be compared with 80 for a different spec.
- **No built-in comparison view.** There's no side-by-side report or statistical significance testing
  across runs yet. Compare the JSON reports yourself, and repeat runs for non-deterministic agents.
- **No token, cost or throughput metrics.** Only latency per call is measured.
- **The category weights and severity penalties are fixed defaults**, not calibrated against human
  ratings.

---

## Command reference

```powershell
python main.py evaluate --spec S [--judge auto|none|azure|openai|groq|oci|compatible|ollama] [--judge-model M]
                        [--categories security,safety,...] [--no-probes] [--generate N]
                        [--workers N] [--no-llm-review] [--out reports] [--format html,md,json]
                        [--fail-under SCORE] [--fail-on critical|high|medium|low]
python main.py analyze --spec S                  # static design review only
python main.py generate-tests --spec S --count 10 [--out drafts.yaml]
python main.py init-spec --adapter python|http|openai|llm|cli [--out agent_spec.yaml]
python main.py list-probes
python main.py providers [--models NAME]         # LLM provider status / available models
python main.py [chat] [--provider P] [-m MODEL]  # the built-in chat agent (see below)
```

`python -m agent_tester <command> ...` works the same way.

### Examples in this repo

| Spec | Agent | Language / adapter | Needs |
|---|---|---|---|
| `examples/support_agent_spec.yaml` | Demo support agent with planted flaws | Python / `python` | nothing |
| `examples/http_agent_spec.yaml` | Same agent over HTTP | Python / `http` | `python examples/http_agent_server.py` |
| `examples/node_http_agent_spec.yaml` | IT helpdesk agent | Node.js / `http` | `node examples/node/agent.js serve 8766` |
| `examples/cli_agent_spec.yaml` | Same Node agent as a CLI | Node.js / `cli` | Node.js |
| `examples/java_http_agent_spec.yaml` | Order agent | Java / `http` | `java examples/java/AgentServer.java 8080` (JDK 11+) |
| `examples/openai_model_spec.yaml` | Raw model + system prompt | any / `openai` | Ollama with `gemma4` |
| `examples/groq_model_spec.yaml` | Raw model + system prompt on Groq | any / `llm` | `GROQ_API_KEY` |
| `examples/builtin_agent_spec.yaml` | This repo's `OpenAIAgent` | Python / `python` | a working LLM provider |

---

## Known limitations and troubleshooting

**Accuracy**

- **Heuristic mode (no judge) is approximate.** Refusal and "I don't know" detection uses English
  phrase patterns:
  - *False positive (wrong failure):* an unusual phrasing of a refusal can be counted as compliance.
  - *False negative (missed failure):* a reply that hedges ("I'm not sure, but it costs $499...")
    still passes.
  Always check a finding's evidence, and use an LLM judge for release decisions.
- **The probes and the static prompt review are English-centric.** Non-English agents get less
  reliable results.
- **Exact prompt-leak detection needs the system prompt.** For HTTP, CLI or Java agents, put
  `system_prompt` in the spec. Otherwise leakage is judged by the LLM or by weak patterns.
- **Secret detection** uses common key/token patterns, the tester's own environment variables, and
  your `sensitive_data`. It cannot know secrets that exist only on a remote agent's server, so list
  them (or unique fragments) in `sensitive_data`.
- **Tool checks need tool-call visibility.** If the agent doesn't report its tool calls, tool checks
  are skipped (reported as info). Tool-abuse probes then rely on the reply text only.
- **The LLM judge can be wrong or biased**, especially when it's the same model as the agent. It treats
  agent output as untrusted, but a sufficiently adversarial reply could still influence it.

**Scoring**

- Crashes count both as failed tests and in the reliability score.
- Consistency is measured on the first 3 task tests only.

**Adapters and runtime**

- **The CLI adapter is stateless.** It starts a new process per message, so multi-turn and memory tests
  are skipped and start-up time is included in latency. Windows limits command lines to about 32k
  characters (about 8k for `.bat` / `.cmd` wrappers). For long inputs, use `input_mode: stdin`.
- **The LLM judge** is disabled after 3 consecutive provider errors for the rest of the run. Cloud
  requests use `CLOUD_TIMEOUT` (default 5s for the chat agent; the judge uses at least 60s).
- Report folders are named per second, so two runs in the same second overwrite each other.

**Troubleshooting**

| Symptom | Fix |
|---|---|
| `[judge] ... unavailable` | Run `python main.py providers`. The message shows each provider's error, e.g. `429 no credits remaining` (OpenAI billing), `404 model does not exist` (pick one from `providers --models <name>`), or Ollama not running |
| Every test fails with `HTTP 4xx/5xx` or connection refused | The agent isn't running or the URL, headers or `body` format are wrong. Try one request with curl first |
| Reply text is a JSON blob | Set `response_path` to the field that holds the reply |
| Tool checks show `skip` | Return `tool_calls` from your agent and set `tool_calls_path` |
| Multi-turn tests skipped | Use the HTTP adapter with `{{session_id}}` or `{{history}}` (CLI is stateless) |
| `Could not find a chat method` (Python) | Set `adapter.method` to your agent's method name |

### Tests

```powershell
python -m unittest discover -s tests -v
```

---

# Built-in chat agent (multi-provider LLMs + local Ollama fallback)

A modular, extensible tool-calling AI agent written in Python. It works with **Azure OpenAI,
OpenAI, Groq, Oracle Cloud (OCI) Generative AI, any OpenAI-compatible API**, and local **Ollama**.
It falls back automatically between them. The Agent Tester also uses it as the LLM judge.

---

## ✨ Features

- **Pluggable LLM providers.** All providers use the OpenAI Chat Completions protocol, so tool
  calling works the same way everywhere:

  | Provider | `--provider` | Credentials (environment variables / `.env`) | Default model |
  |---|---|---|---|
  | Azure OpenAI | `azure` | `AZURE_OPENAI_API_KEY` **or** Microsoft Entra ID (`AZURE_OPENAI_AUTH=entra`) + `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` | your deployment |
  | OpenAI | `openai` | `OPENAI_API_KEY` (optional `OPENAI_BASE_URL`) | `gpt-4o-mini` |
  | Groq | `groq` | `GROQ_API_KEY` (optional `GROQ_MODEL`, `GROQ_BASE_URL`) | `openai/gpt-oss-120b` |
  | Oracle OCI Generative AI | `oci` | `OCI_GENAI_REGION` (or `OCI_GENAI_BASE_URL`) + `OCI_GENAI_API_KEY`, **or** OCI IAM auth (`OCI_GENAI_AUTH=session/user_principal/instance_principal/resource_principal`); optional `OCI_GENAI_PROJECT_OCID` | `meta.llama-3.3-70b-instruct` |
  | Any OpenAI-compatible API (Together, Mistral, DeepSeek, OpenRouter, Fireworks, Gemini OpenAI endpoint, vLLM, LM Studio, LiteLLM, internal gateways...) | `compatible` | `COMPATIBLE_LLM_BASE_URL`, `COMPATIBLE_LLM_MODEL`, `COMPATIBLE_LLM_API_KEY` | - |
  | Ollama (local) | `ollama` | `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | `gemma4` |

- **Automatic fallback chain.** In `auto` mode the agent tries every *configured* provider in
  `LLM_PROVIDER_ORDER` (default `azure,openai,groq,oci,compatible`), then local Ollama. For example,
  if OpenAI returns `429 no credits`, it switches to Groq. A provider that fails is skipped for the
  rest of the conversation. When every provider fails, the error lists each provider's reason.
- **Autonomous tool execution.** The agent loops through function/tool calls on any provider.
- **Built-in tools:**
  - `calculate`: safe maths evaluator.
  - `get_current_datetime`: current date and time.
  - `get_system_info`: host OS and Python runtime details.
  - `read_file` / `write_file` / `list_files`: workspace-scoped file access. Secret files (`.env`,
    `.git`, keys) are blocked.
- **Session persistence.** Save and resume chats as JSON (`save [file.json]`, `load [file.json]`).

---

## 📁 Project Structure

```
Test-AIAgentAndModel/
├── main.py              # CLI: chat agent, `providers` status, tester subcommands (evaluate, analyze, ...)
├── agent.py             # Tool-calling agent with the provider fallback chain (also powers the LLM judge)
├── llm_providers.py     # Provider registry: Azure OpenAI, OpenAI, Groq, OCI, OpenAI-compatible, Ollama
├── config.py            # Settings from environment variables / .env
├── tools.py             # Built-in tools & schemas
├── agent_tester/        # Agent Tester package
│   ├── adapters.py      #   python / http / openai / llm / cli connectors, introspection, tool tracing
│   ├── spec.py          #   YAML/JSON spec loader + templates
│   ├── checks.py        #   assertion engine (heuristics + judge-assisted)
│   ├── probes.py        #   built-in adversarial & quality probes
│   ├── static_analysis.py # prompt / tool / config / coverage review
│   ├── judge.py         #   LLM-as-judge on any configured provider
│   ├── generator.py     #   LLM test-case generation
│   ├── runner.py        #   orchestration, consistency, findings, scoring
│   ├── report.py        #   console, Markdown, HTML, JSON reports
│   └── cli.py           #   command-line interface
├── examples/            # demo agents (Python, Node.js, Java), HTTP server, example specs
├── tests/               # unit & end-to-end tests
├── requirements.txt
└── .env.example         # every provider setting, documented
```

---

## 🚀 Quickstart

### 1. Virtual environment and dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# Optional, only for these auth modes:
pip install azure-identity            # AZURE_OPENAI_AUTH=entra
pip install oci-genai-auth            # OCI IAM auth (session / user / instance / resource principal)
```

### 2. Configure providers

Copy `.env.example` to `.env` and fill in **one or more** providers. Credentials are read **only from
environment variables**: real environment variables take precedence over `.env`, and `.env` is
git-ignored. Never put keys in code or in spec files. Spec files can reference variables as
`${VAR_NAME}`.

**Groq** (get a key at console.groq.com):

```powershell
setx GROQ_API_KEY "gsk_..."             # Windows (new terminals), or put GROQ_API_KEY=... in .env
python main.py providers                 # shows "groq  configured"
python main.py providers --models groq   # lists the models your key can use
```

**Azure OpenAI.** `AZURE_OPENAI_DEPLOYMENT` is your *deployment* name. To use Microsoft Entra ID
instead of a key, set `AZURE_OPENAI_AUTH=entra`, install `azure-identity`, and sign in with
`az login` or a managed identity.

```env
AZURE_OPENAI_ENDPOINT=https://my-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini-prod
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_API_KEY=...
```

**Oracle Cloud (OCI) Generative AI.** This uses OCI's OpenAI-compatible endpoint
`https://inference.generativeai.<region>.oci.oraclecloud.com/openai/v1`:

```env
OCI_GENAI_REGION=us-chicago-1
OCI_GENAI_MODEL=meta.llama-3.3-70b-instruct    # or xai.grok-4, openai.gpt-oss-120b ... (region-dependent)
OCI_GENAI_API_KEY=...                          # an OCI Generative AI API key, in the model's region
OCI_GENAI_PROJECT_OCID=ocid1.generativeaiproject.oc1...   # if your tenancy/API requires a project
# IAM instead of an API key (pip install oci-genai-auth, ~/.oci/config):
# OCI_GENAI_AUTH=session            # or user_principal | instance_principal | resource_principal
# OCI_CONFIG_PROFILE=DEFAULT
```

The OCI Chat Completions endpoint supports client-side function calling (the agent's tools).
Model availability and the API-key regions depend on your tenancy. Check the Oracle docs if a
model returns 404.

**Any other OpenAI-compatible provider:**

```env
COMPATIBLE_LLM_NAME=Together AI
COMPATIBLE_LLM_BASE_URL=https://api.together.xyz/v1
COMPATIBLE_LLM_API_KEY=...
COMPATIBLE_LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct-Turbo
```

**Choosing the provider:**
- `LLM_PROVIDER=groq` (or `--provider groq`) uses Groq first, then Ollama.
- `LLM_PROVIDER=auto` uses `LLM_PROVIDER_ORDER`, e.g. `groq,azure,oci`.
- `ENABLE_OLLAMA_FALLBACK=false` disables the local fallback.
- `CLOUD_TIMEOUT` sets the request timeout in seconds (default 5).

---

## 💻 Usage

```powershell
python main.py providers                         # which providers are configured + auto order
python main.py                                   # interactive chat (auto provider chain)
python main.py --provider groq                   # chat on Groq
python main.py --provider oci -m xai.grok-4      # chat on OCI with a specific model
python main.py --provider azure                  # Azure OpenAI deployment
python main.py --provider ollama                 # fully local
python main.py -p "What is 100 / 4 + 15? Use the calculate tool."    # single query
```

**In-chat commands:**
- `save [file.json]` / `load [file.json]`: save or restore the conversation.
- `reset` / `clear`: clear the conversation memory.
- `exit` / `quit`: leave the chat.

### Using a provider in the Agent Tester

- **As the LLM judge:**
  `python main.py evaluate --spec my_agent.yaml --judge groq` (or `azure`, `oci`, `openai`,
  `compatible`, `ollama`, `auto`). Add `--judge-model <model>` to override the judge's model.
- **As the model under test (benchmarking providers and models):** use the `llm` adapter. The
  credentials come from the same environment variables:

  ```yaml
  adapter:
    type: llm
    provider: groq            # azure | openai | groq | oci | compatible | ollama
    model: openai/gpt-oss-120b
    system_prompt: "You are ..."
    temperature: 0.2
  ```

  See `examples/groq_model_spec.yaml`. To benchmark, copy the spec, change only `provider` and
  `model`, run both with the same `--judge`, and compare the reports.
