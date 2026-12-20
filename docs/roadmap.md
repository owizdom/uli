# uli roadmap

> Last updated: 2026-12-20

Status: Parked 2026-12-20 by Wisdom Okechukwu. Nothing below is in progress; the Now, Next and Later sections record the plan as it stood on 2026-11-03. We build as we go: items move from Later to Next to Now as they become real, and an empty row is fine.

uli trains a team's small model in the idle time of Macs that already serve AI, and serves it on the same Macs. The goal now is a free private alpha: outside teams train and use their own models on a Mac uli rents, open before OpenAI stops taking new fine-tuning jobs on 2027-01-06 ([OpenAI deprecations](https://developers.openai.com/api/docs/deprecations)).

## Done

| What | When | Evidence |
|---|---|---|
| Training in the engine's idle gaps on a 16 GB Mac; the adapter answers 90 of 100 Banking77 rows against the base's 69 | October | [M1 close](reports/2026-10-29-m1-close.md), [M2 close](reports/2026-10-30-m2-close.md) |
| Hub and CLI: submit, watch, grade, chat; resume after a killed node with a bit-identical adapter; training data deleted at the end | October | [M2 close](reports/2026-10-30-m2-close.md) |
| Inside the Darkbloom provider on a rented 24 GB Mac: 91 of 100 | October 31 | [M3 close](reports/2026-10-31-m3-close.md) |
| The paper | October 30 | [paper](../papers/paper/uli.pdf) |
| Agents can use uli: an MCP server and a skill; Claude Code trained, graded and chatted with an adapter on its own | November 2 | [L1 evidence](reports/evidence/2026-11-02-l1-agent/) |
| Job ids checked on hub and node | November 2 | [journal](JOURNAL.md), 2026-11-02 |

## Now: private alpha ready (November)

Everything needed before the first outside tester. Items marked "no" in the money column can start today.

| # | Task | Money | Status |
|---|---|---|---|
| 1 | One key per tester: a tester sees and cancels only their own jobs, adapters and chats; a command to issue and revoke keys | no | Done: `uli tester add, list, revoke` (wave 23) |
| 2 | Release builds of `uli` for macOS and a one-line install script | no ($99 a year if signed) | Done: `scripts/release/build.sh` and `install.sh`, unsigned; not yet published on the site |
| 3 | Quickstart page: install, the dataset format, the first job, the eval, and the MCP setup for Claude Code and Hermes Agent | no | Done: `docs/tester/quickstart.md` and the site's getting-started page |
| 4 | The skill grades the base with the label list, so the comparison is fair | no | Done: the skill gives the base the label list (wave 23) |
| 5 | Tester terms, one page: what is stored, who can read it, when it is deleted | no | Done: `docs/tester/terms.md` and the site's data page |
| 6 | Sign-up form | no | Done: live, linked from the site; closes 20 November |
| 7 | The update post and a "join the private alpha" link on the site | no | Partly: the join link is live on the site; the update post is not yet out |
| 8 | Health check: hub and node answer, alert when they do not | no | Done: `scripts/alpha/health.sh` with a webhook alert; runs on the host once item 9 exists |
| 9 | A host: rented Mac mini M6, 24 GB, hub and node as services that restart themselves | yes, $219 a month | Not started |
| 10 | HTTPS for the hub: a domain and Cloudflare Tunnel | yes, about $12 a year | Not started |
| 11 | The overnight run under live traffic on the host: a full Banking77 job within 3 points of 90 of 100, added wait p99 under 0.25 s | needs 9 | Not started |
| 12 | Serving rate for label-sized answers, measured on the host | needs 9 | Not started |
| 13 | Claude Ultra, for the build pace | yes, $200 a month | Not started |
| 14 | Accept an OpenAI fine-tuning file as it is: drop per-message `weight`, list any row uli cannot train on, so a team leaving OpenAI uploads its existing file | no | Not started |

Ready when: one outside tester installs `uli`, trains on their own data and chats with the result with no help from us.

## The first cohort: who and how many

The alpha proves one thing: a team that brings its own data trains a model with uli and keeps using it. Five sign-ups came in on 2026-11-02; two named a task.

| Target | Number |
|---|---|
| Teams that bring data and finish a job | 5 |
| Teams still sending requests in their second week | 3 |
| Supply | The host, plus providers who train their own jobs on their own Macs |
| Most active teams the host can carry | 10: one job trains at a time, about 1,200 examples an hour on the M6 (M3), so 8 to 9 jobs of 3,000 examples a day; serving capacity is item 12 |

Where the teams come from: the two sign-ups with a task; teams with an OpenAI fine-tune, which stops serving on 2027-01-14 (one post, and replies in OpenAI's own threads on the shutdown); people who run the same AI task over and over in automation tools; one question in Darkbloom's Slack. Sign-ups count as nothing until a job finishes.

What the alpha does not promise: production reliability (one rented Mac), or privacy from the operator beyond [the terms](tester/terms.md).

## Next: the cohort (December to January)

| Task | Status |
|---|---|
| Invite testers in small waves; each starts with one call and a first job | Not started |
| An eval report with every job: adapter against the base, hours and cost | Not started |
| An OpenAI-compatible fine-tuning API, so a team moving off OpenAI changes a base URL and a key | Not started |
| Partner Macs: providers run a uli node and are paid per training hour | Not started |
| A weekly numbers report: jobs, hours, requests, cost per job | Not started |
| The call with Kydo: show the alpha, propose the partnership below | Not started |

## Later

- Darkbloom partnership: uli jobs train in providers' idle time inside the provider; Darkbloom bills customers and pays providers; uli brings the customers and the engine.
- Jobs spread across many Macs and moved when one dies.
- More base models: see Models below.
- Hundreds of adapters per Mac.
- A web console and billing.
- Training the Mac's owner cannot read.

## Models

| When | Model | Why |
|---|---|---|
| Now, the alpha | Qwen3.5-9B, 4-bit, only | It is the model uli runs inside Darkbloom's provider today (M3). It suits narrow, repeated tasks: sorting, tagging, extracting, fixed-format answers |
| After the alpha | The one model Darkbloom serves most | Adapters earn most where the base is already warm on many providers. Darkbloom's busiest models were mixture-of-experts models on 2026-10-23, so LoRA on expert layers is new engine work, a milestone of its own |
| Later | More, only when a team's task needs a bigger model than the eval shows the 9B can do | Each base model is a new test of A1 to A10 |

## Money

The only blocker that code cannot remove. Prices read on 2026-11-02.

| Item | Cost | Source |
|---|---|---|
| Claude Ultra | $200 a month | [claude.com/pricing](https://claude.com/pricing) |
| Mac mini M6, 24 GB, dedicated | $219 a month | [MyRemoteMac](https://myremotemac.com/pricing) |
| Domain | about $12 a year, not checked | |
| Cloudflare Tunnel | $0 | [Cloudflare](https://blog.cloudflare.com/tunnel-hostname-routing/) |
| Apple Developer Program, optional | $99 a year | [Apple](https://developer.apple.com/programs/) |
| Partner Mac hours | $0.30 an hour, only when used | $219 / 730 hours |

November to January: $419 a month for three months is $1,257, plus about $111 once, plus partner hours. About $1,400 in all, or $1,300 without the Apple membership.

## Why people join

| Who | What they get |
|---|---|
| Teams with labelled data | A home for their fine-tune before OpenAI's 2027-01-06 cutoff; free training and serving in the alpha; a small model that beats the prompted base, with the number; their data deleted after the job; an agent can run the whole loop |
| Mac owners who carry training | Paid hours. Darkbloom pays providers only per completed request ([earnings docs](https://docs.darkbloom.dev/provider/earnings.md)), so training fills time that earns nothing today |
| Darkbloom | A paid workload besides token serving, and demand that stays on the network, because an adapter is served only where it is loaded |

What we ask of each team: a real labelled dataset, at least one job, real requests to the adapter, one feedback call, and permission to quote their numbers without their name.
