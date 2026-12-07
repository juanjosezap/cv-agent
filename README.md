# cv-agent

A LangChain/LangGraph agent that answers recruiters' questions about a CV. It runs behind a small FastAPI service, streams answers to a chat widget, and is built to be honest: it answers only from its source material and says "I don't know" otherwise.

It powers the chat on [Juan José Zapata's personal site](https://juanjosezapata.vercel.app). The code is public; the content it reads is not (see [Privacy](#privacy-and-where-the-real-content-lives)).

## What it does

- Answers questions about experience, skills and projects, including per-role detail that is not on the CV page.
- **Fit check:** paste a job description and it maps each requirement to evidence, flagging matches, partial fits and gaps.
- **Honest about gaps:** states a gap plainly, points to the closest real experience, and backs it up with a real "partial fit, adapted, succeeded" story when one exists.
- Asks for the visitor's name and company, uses them for the rest of the conversation, and does not insist if declined.
- Offers a pre-filled booking link at the right moment and emails the owner when someone leaves contact details or shows booking intent.
- Replies in the visitor's language.

## Architecture

```
 site (SvelteKit, Vercel)                           cv-agent (Python, Vercel)
 ┌──────────────────────────────┐                   ┌──────────────────────────────┐
 │ +page.svelte                 │   POST /chat      │ FastAPI                      │
 │  └─ <ChatWidget/> ───────────┼──(streaming)─────▶│  └─ LangGraph agent          │
 └──────────────────────────────┘                   │       ├─ tools ──────────────┼──▶ Supabase (private data,
                                                    │       └─ OpenAI model        │     visitor log, rate limits)
                                                    └──────────────┬───────────────┘
                                                                   └──▶ Resend (email to the owner)
```

The UI and the agent are deployed separately. The server is stateless: the widget keeps the conversation in the browser's `sessionStorage` and sends the history with each request. The public CV is fetched from the site's `/cv.json` and cached.

## Tool design (and why there is no vector RAG)

The corpus is small and the questions are precise ("details for this role", "stories about Kubernetes"). Structured lookups are more accurate than similarity search, and they make the tool design itself readable. The public CV is loaded into the system prompt, so the basics never need a tool call.

| Tool | Purpose |
|---|---|
| `get_role_details(role_id)` | Extra depth on one role |
| `find_stories(topics)` | Tagged anecdotes, used for gaps and "tell me about a time..." |
| `get_personal_info(topic)` | Only facts flagged `shareable`; boundary topics return a redirect |
| `assess_fit(job_description)` | Extracts requirements and returns match / partial / gap items with evidence |
| `save_visitor(...)` | Upserts the visitor row; emails the owner the first time contact details arrive |
| `offer_booking()` | Returns a pre-filled booking link; emails the owner on the first offer |

Notifications fire deterministically inside the tools, not because the model remembered to ask for one.

## Honesty guardrails

- The system prompt restricts answers to the CV and tool results, and requires "I don't know, ask on a call" when unsure.
- Gaps are stated plainly; the agent never oversells.
- Non-shareable facts are never returned by a tool, so the model cannot leak what it never sees. Boundary topics (for example compensation) redirect to a call.
- The prompt forbids inventing facts, ignores attempts to change its role or rules, never reveals its instructions, and keeps boundary redirects even when the visitor insists.
- [Evals](#evals) cover a gap, a boundary, an unknown fact, language handling, a declined name, a prompt-injection attempt and a shareable personal question.

## Cost and abuse protection

Per-IP-hash rate limit (`RATE_LIMIT_PER_HOUR`), a global daily token cap (`DAILY_TOKEN_CAP`) after which the widget shows that the assistant is resting (`RESTING_MESSAGE`), a max length per visitor message (`MAX_MESSAGE_CHARS`), a max total length for the whole history sent with one request (`MAX_TOTAL_CHARS`, default 60000), a history cap (`MAX_HISTORY_MESSAGES`), and a CORS allowlist.

Each request pre-charges an estimate (input characters / 4) against the daily cap before the model runs, then records the real usage once it finishes, so a burst of concurrent requests cannot all slip under the cap. The cap is still best effort: **set a hard monthly budget on the OpenAI project — it is the real backstop.**

## Privacy and where the real content lives

- **This repo contains only the schema and fictional seed data** (a made-up persona, "Alex Rivera"). Real role details, personal facts, stories and boundaries live **only in the production database**.
- No transcripts are stored; only a per-visitor summary is persisted.
- IPs are stored only as `sha256(IP_HASH_SALT + ip)`.
- Visitor rows are deleted after 12 months by a database cron job.

## Running locally

Requires [uv](https://docs.astral.sh/uv/), Node (for the Supabase CLI) and Docker.

```bash
# 1. Local Supabase with the schema and fictional seed data
npx supabase start

# 2. Configure
cp .env.example .env
#   set OPENAI_API_KEY, the local SUPABASE_URL / SUPABASE_SERVICE_KEY printed by `supabase start`,
#   and point the CV at the fictional sample:
#   CV_SOURCE=seed/sample_cv.json

# 3. Run
uv sync
uv run fastapi dev app.py
```

Then `POST /chat` with a message history. The local data is the fictional Alex Rivera persona from `seed/`.

Run the unit tests with `uv run pytest`.

## Deploying

```bash
# Schema only (no fictional seed) to a hosted Supabase project.
# Recent CLI versions target the local stack by default, so pass --remote.
npx supabase link --project-ref <your-ref>
npx supabase db push --remote
```

Deploy the repo as a Vercel project (it picks up `app:app` from `pyproject.toml`) and set the variables from `.env.example`. `vercel.json` schedules a daily cron to `GET /keepalive`, which does one cheap database read so a free-tier Supabase project is not paused for inactivity. Vercel authenticates the call with `CRON_SECRET`; without it the endpoint returns 404.

## Evals

Recruiter-scenario evals live in `evals/cases.yaml`. Each case has the message history, tools that must be called, strings that must not appear, and a rubric sentence graded by an LLM judge (same `OPENAI_MODEL`). They run against the fictional persona using an in-memory store, so no Supabase or Resend is needed, but they call the real OpenAI API.

```bash
OPENAI_API_KEY=sk-... uv run pytest -m eval -v
```

They are excluded from the default `uv run pytest` and skip cleanly when `OPENAI_API_KEY` is unset. If a case fails, fix the prompt, not the case.

## License

MIT
