# uli roadmap

> Last updated: 2026-11-02

Status: Revised 2026-11-02 from the roadmap approved 2026-10-31. Awaiting Wisdom Okechukwu. Prices were read on 2026-11-02 from the linked pages; check them again before paying.

The goal for the next eight weeks: a private alpha where outside teams train and use their own small models on a Mac uli rents, open before OpenAI stops taking new fine-tuning jobs on 2027-01-06, and shown to Darkbloom as something that already works.

## Where uli stands

| Proven | Evidence |
|---|---|
| A Mac trains a LoRA adapter in the engine's idle gaps and serves it beside other adapters on one base: 90 of 100 Banking77 rows against the base's 69 with every label | [M2 close](reports/2026-10-30-m2-close.md) (A8), [M1 close](reports/2026-10-29-m1-close.md) (A4) |
| Training adds at most 0.134 s p99 to a waiting request on the 16 GiB Mac | [M1 close](reports/2026-10-29-m1-close.md), [paper](../papers/paper/uli.pdf) |
| Inside the patched Darkbloom provider on a rented 24 GiB M6: 91 of 100, time to first token p99 0.130 s without training and 0.159 s during it | [M3 close](reports/2026-10-31-m3-close.md) |
| A hub and CLI run jobs, resume one after its node is killed with a bit-identical adapter, and delete training data at the end | [M2 close](reports/2026-10-30-m2-close.md) |
| An agent trains, grades and chats with an adapter through `uli mcp` with no input after the prompt; other applications were closed mid-run, and the approver ruled that L1 counts | [L1 evidence](reports/evidence/2026-11-02-l1-agent/) |

| Not yet true | Why it blocks testers |
|---|---|
| uli runs only on a work laptop | No one can be hosted on it |
| One API key serves everyone; plain HTTP | Testers would see each other's jobs, over the open internet |
| No adapter has been graded after training under live traffic | The paper's main caveat |

## Where the alpha runs, and what it costs

The development Mac is the approver's work laptop and cannot host testers (approver, 2026-11-02). The L1 run on it stalled 18 minutes until other applications closed ([journal](JOURNAL.md), 2026-11-02). The alpha needs a Mac that does nothing else.

| Option | Cost | For | Against |
|---|---|---|---|
| A. One rented Mac mini M6, 24 GB, hub and node on it (recommended) | $219 a month at [MyRemoteMac](https://myremotemac.com/pricing), dedicated, no setup fee, 24-hour minimum | The chip and memory M3 passed on; testers' data stays on a machine uli controls | Paid whether used or not |
| A'. Mac mini M4, 24 GB, same vendor | $129 a month | 40% cheaper | Training speed on M4 not measured |
| B. One Mac of the Darkbloom provider who runs 7 devices, running a uli node | Paid per training hour, $0.30 to start ($219 / 730 hours) | Pays only for use; a provider paid for training before the Darkbloom call | A stranger's Mac holds a tester's data |
| C. Darkbloom's network, through the M3 patch | Set with Darkbloom | No second model in memory; any 24 GB provider | Needs Darkbloom to ship the patch |

One M6 is enough. M3 trained 6,000 Banking77 examples in 5 h 02 min, about 3.0 s each ([M3 close](reports/2026-10-31-m3-close.md), M3-A3). A 1,000-row job for 3 epochs is about 2.5 hours, and ten teams with three such jobs each need about 75 hours over six weeks, under 10% of one Mac [INFERENCE]. A second Mac is rented only when a job waits more than a day.

Budget, November to January: $657 for the M6, about $23 for partner hours (75 hours at $0.30, if all ran on option B) [INFERENCE], and TLS at a cost not yet confirmed. About $680 in all.

## Step 1: alpha-ready (November 3 to 23)

| Item | Done when |
|---|---|
| A rented Mac (M6, 24 GB) runs the hub and a node as services | Both restart on their own after a crash or reboot |
| TLS in front of the hub | A tester reaches it by `https://` name only |
| One key per tester | A tester lists, reads and cancels only their own jobs, adapters and chats; anything else is a 404, each case a test |
| The loaded run, on the rented Mac | A full Banking77 job under the A2 load ends without help, within 3 points of 90 of 100, added wait p99 under 0.25 s; requests per second for label-sized answers in a report |
| Onboarding | A quickstart page (install `uli`, the dataset format, the MCP config, the first job); the skill grades the base with the label list |
| Sign-up form and update post | Drafted, approved and sent |

Exit: one outside tester, the Darkbloom provider who runs 7 devices and asked for an agent interface on X on 2026-10-31, trains and chats from their own machine with no help from us.

## Step 2: the cohort (late November to January)

| Item | Done when |
|---|---|
| Invite in waves of three, up to ten teams | Each wave starts with one call and its first job |
| An eval report with every job | Adapter against the prompted base on held-out rows, and the hours and cost of the run |
| An OpenAI-compatible fine-tuning surface | Files, jobs and chat with the fine-tuned model id, so a team moving off OpenAI changes a base URL and a key |
| Measure the alpha | Jobs, training hours, requests and cost per job, weekly, in a report |
| One partner Mac (option B above) | One consenting tester's job trains on the provider's Mac and the provider is paid per hour |

Exit: three teams each train on their own data and send at least 1,000 requests; on each team's held-out rows the adapter beats the prompted base.

## Step 3: the Darkbloom partnership (from the call with Kydo)

What uli brings to the call: the alpha running, the sign-up count, the cohort's numbers, and one provider already paid for training hours.

The proposal: uli jobs train in Darkbloom providers' idle gaps through the M3 patch; Darkbloom bills customers and pays providers through its existing payouts; uli brings the customers and the training engine. The agreement and the mapping onto Darkbloom's privacy model (spec 0001 section 4.6) are written then, for this proposal.

Exit: one cohort team's job trains on a Darkbloom provider inside the provider process, and the provider is paid for it.

## Why each party joins

| Party | They get | What it rests on |
|---|---|---|
| Teams with labelled data | A home for their fine-tune: OpenAI's self-serve fine-tuning stops taking new jobs from active customers on 2027-01-06. Free training and serving in the alpha. A small model that beats the prompted base, with the number. Data deleted when the job ends. An agent can run the whole loop | [OpenAI deprecations](https://developers.openai.com/api/docs/deprecations); Banking77 90 against 69 and A10 ([M2 close](reports/2026-10-30-m2-close.md)); [L1](reports/evidence/2026-11-02-l1-agent/) |
| Mac owners who carry training | Paid hours: a 2.5-hour job pays $0.75 at $0.30 an hour. Darkbloom pays providers only per completed request, with no idle reward; the only estimate of that income uli has is an outside one, $10 to $21 per machine a month from Darkbloom's public stats on 2026-09-18, not recorded in this repository, about $0.01 to $0.03 an hour [INFERENCE] | [Darkbloom earnings docs](https://docs.darkbloom.dev/provider/earnings.md) |
| Darkbloom | A paid workload besides token serving. Demand that stays on the network, because an adapter is served only where it is loaded. More earnings per provider from idle gaps, with time to first token p99 moving from 0.130 s to 0.159 s during training. Teams leaving OpenAI | [M3 close](reports/2026-10-31-m3-close.md), M3-A4 and M3-A5 |

What uli asks of each team: a real labelled dataset of a few hundred rows or more, and at least one job. Then about 1,000 requests to the adapter, one 20-minute feedback call, and permission to quote their numbers without their name.

The sign-up form asks for:

- Name, team and email.
- The task in one sentence, with one example input and its label.
- How many rows and labels they have.
- Where the model runs today: an OpenAI fine-tune, a prompted API model, or none.
- Whether they use an agent.
- Consent for their data to train on a Mac uli rents and be deleted after the job. The form says plainly that the Mac's operator can read the data while it trains.
- Requests a day they expect.

## Decisions for the approver

| # | Question | Recommendation |
|---|---|---|
| Q1 | A free alpha paid by uli (about $680), or testers pay at cost? | Free; the dataset, requests and feedback are worth more than the fee |
| Q2 | M6 at $219 or M4 at $129? | M6, the only 24 GB Mac uli has measured |
| Q3 | Pay the 7-device provider for one consenting tester's job? | Yes, so the Darkbloom call shows a provider paid for training |

## Later, once Step 3 sets the shape

- Jobs placed across many Macs, moved when a node dies.
- More bases, each passing an A1-style learning test first.
- Hundreds of adapters per node.
- A web console and billing.
- Training inside the hardened provider process, so the Mac's owner cannot read the data.

## Checkpoints

| When | If | Then |
|---|---|---|
| End of Step 1 | The loaded run misses the quality or wait bound | Fix the scheduler before anyone is invited |
| December 15 | Fewer than three teams signed up | Narrow the pitch to teams with an OpenAI fine-tune to move |
| The Kydo call | Darkbloom declines | Keep paying partner providers per training hour on uli's own node |
| Any time | Cost per job above what OpenAI charged for the same job | Fix the cost before adding features |

## What uli will not build

A race on price per token, its own GPU cluster, a general chatbot, or its own verification scheme.

## How the work runs

Each step's items become specs with failing tests first, implementers in worktrees, an independent review and a close report, as M0 to M3 and wave 22 were. Numbers that reach a post, the form or a call come from a report.
