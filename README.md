# AI Automation Workflows

Small, working building blocks for AI-powered business automation:

1. **An importable n8n lead-triage workflow** — a webhook receives a lead,
   the payload is normalised and validated, an LLM classifies it
   hot / warm / cold with a reason and next action, and the lead is routed
   to a different follow-up path per label, with a team notification.
2. **A provider-agnostic Python LLM router** — one interface over
   DeepSeek, OpenAI, Anthropic (Claude) and Google Gemini, with retries
   and automatic fallback to the next provider when one is down or
   rate-limited.

This is a portfolio / demo system built to show the design patterns end
to end. The CRM/sheet and Slack steps are clearly marked placeholders you
swap for your real tools; the classification, routing, validation and
fallback logic are complete and tested.

## Architecture

```
Lead form / CRM / Zapier
        │  POST {name, email, company, message}
        ▼
n8n: Lead Webhook
        ▼
Normalize & Validate ──invalid──▶ Log Invalid Payload (quarantine)
        │ valid
        ▼
LLM Classify (HTTP) ──▶ Parse Classification (defensive JSON parse,
        │                safe "warm + manual review" fallback)
        ▼
Route by Label ── hot  ─▶ create deal + task today ──┐
                 ├─ warm ─▶ nurture sequence ────────┤
                 └─ cold ─▶ archive with reason ─────┤
                                                     ▼
                                              Notify Team (Slack)
```

The Python router implements the same idea in code for services that
should not depend on a single LLM vendor:

```
complete(prompt) ─▶ DeepSeek ─fail─▶ OpenAI ─fail─▶ Anthropic ─fail─▶ Gemini
                    (retries with exponential backoff at each step)
```

## Repository layout

| Path | What it is |
| --- | --- |
| `n8n/lead-triage-workflow.json` | Importable n8n workflow (12 nodes, incl. setup sticky note) |
| `python/llm_router.py` | Multi-provider LLM router, standard library only |
| `python/test_llm_router.py` | Unit tests, fully mocked — no network, no keys |
| `requirements.txt` | Nothing required at runtime; pytest optional for tests |
| `.env.example` | The environment variables the router reads |

## Run the n8n workflow

1. In n8n: **Workflows → Import from File** → select
   `n8n/lead-triage-workflow.json`.
2. Create an **HTTP Header Auth** credential
   (`Authorization: Bearer <your API key>`) and attach it to the
   **LLM Classify (HTTP)** node. It points at DeepSeek by default;
   change the URL/model/body to use OpenAI, Anthropic or Gemini.
3. Replace the Slack webhook URL in **Notify Team**, and swap the three
   *Log … Lead* placeholder nodes for your Google Sheets / CRM nodes —
   the fields they set (`crm_action`, `sla`) show what to write.
4. Activate the workflow and test it:

```bash
curl -X POST https://your-n8n.example.com/webhook/lead-triage \
  -H 'Content-Type: application/json' \
  -d '{"name":"Ada","email":"ada@example.com","company":"Acme",
       "message":"We need pricing this week, budget approved."}'
```

## Run the Python router

No dependencies. Set whichever provider keys you have — unconfigured
providers are skipped automatically:

```bash
cp .env.example .env   # fill in keys, then export them
export DEEPSEEK_API_KEY=...        # and/or OPENAI_API_KEY,
                                   # ANTHROPIC_API_KEY, GEMINI_API_KEY
python python/llm_router.py "Say hello in one short sentence."
```

Use it in code:

```python
from llm_router import LLMRouter

router = LLMRouter()  # DeepSeek -> OpenAI -> Anthropic -> Gemini

# Plain completion with automatic cross-provider fallback
text = router.complete("Summarise this ticket: ...")

# Structured output for automation decisions (classification, routing)
result = router.complete_json(
    "Classify this lead as hot/warm/cold with a reason: " + lead_text,
    required_keys=["label", "reason"],
)
print(result["label"], "answered by", router.last_provider)
```

## Design decisions

- **Keys from the environment only.** Nothing secret is hard-coded or
  committed; `.env.example` documents the variable names.
- **Fallback over failure.** A 429/5xx/timeout from one provider retries
  with exponential backoff, then moves to the next provider, so a single
  vendor outage does not stop the pipeline.
- **Defensive parsing.** Models occasionally wrap JSON in code fences or
  add commentary; both the n8n workflow and `complete_json` strip fences,
  validate required keys, and fall back to a safe default
  (`warm` + manual review) instead of crashing.
- **Bad input is quarantined, not dropped.** Invalid leads are routed to
  a separate branch with the reason attached, so nothing disappears
  silently.
- **Testable without the network.** The router's HTTP transport is
  injectable, so the test suite mocks every provider.

## Tests

```bash
cd python
python -m unittest test_llm_router -v   # or: python -m pytest -v
```

13 tests cover: first-provider success, retry-then-fallback, all-providers
-down error reporting, skipping unconfigured providers, per-provider
request/response shapes (DeepSeek/OpenAI/Anthropic/Gemini), malformed
response recovery, and JSON parsing/validation.
