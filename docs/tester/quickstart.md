# Quickstart for alpha testers

> Last updated: 2026-11-03

How to train a small model on your own labelled data with uli, check that it beats the base model, and chat with it. Written for testers in the private alpha; the whole first run takes about ten minutes of your time plus the training.

## Prerequisites

- A Mac with Apple silicon and a terminal.
- Your tester key and the hub address, both from your welcome email. Your key is shown to you once; keep it private.
- A labelled dataset of a few hundred rows or more (step 3 shows the format).

## Steps

1. Install `uli` with the command from your welcome email. It downloads the build, checks its SHA-256, and installs `uli` to `~/.local/bin`. If `uli` is not found afterwards, add that folder to your `PATH`.

2. Point `uli` at the hub:

   ```
   export ULI_HUB=https://HUB-ADDRESS
   export ULI_API_KEY=YOUR-TESTER-KEY
   ```

3. Write your data as chat JSONL, one example per line: an optional system message, one user message, one assistant message holding the label. Keep labels short, because grading compares the first line of the answer with the label exactly.

   ```
   {"messages":[{"role":"system","content":"Classify the support ticket."},{"role":"user","content":"My card has not arrived"},{"role":"assistant","content":"card_not_arriving"}]}
   ```

   Keep a second file of held-out rows in the same format, and never put a held-out row in the training file.

4. Submit the job. Names use lowercase letters, digits, dots, dashes and underscores.

   ```
   uli submit train.jsonl --base qwen3.5-9b --name my-first-model
   ```

   `uli` checks every row before uploading and refuses the file if any row breaks the format, listing the bad lines.

5. Follow it. Training takes from minutes to hours, depending on the size of your data.

   ```
   uli watch my-first-model
   ```

6. Grade it against the base on your held-out rows. Give the base a file listing every label, one per line, so the comparison is fair.

   ```
   uli eval qwen3.5-9b:my-first-model heldout.jsonl --record my-first-model
   uli eval qwen3.5-9b heldout.jsonl --system-file labels.txt --record my-first-model
   ```

7. Chat with your model:

   ```
   uli chat qwen3.5-9b:my-first-model
   ```

## Using an agent

To let an agent run these steps for you, add the uli tools to Claude Code with your key, then give the agent the uli skill (`skills/uli/SKILL.md`, attached to your welcome email):

```
claude mcp add uli -e ULI_HUB=https://HUB-ADDRESS -e ULI_API_KEY=YOUR-TESTER-KEY -- uli mcp
```

Other agents that start a local MCP server from a command, such as Hermes Agent, take the same command and arguments.

## Verify

`uli status` lists your jobs. A finished job shows `succeeded`, and step 6 prints the accuracy of your model and of the base.

## Troubleshooting

| You see | Do this |
|---|---|
| `401 missing or wrong API key` | Check `ULI_API_KEY`. If it still fails, your key may have been revoked; ask for a new one |
| `404 no such job` | Check the name with `uli status`. You only see your own jobs |
| `503 no live node holds ...` | The Mac that trains is offline. Wait a few minutes and try again, then tell us |
| `409 a job with this name exists` | Pick another name. Names are unique across the hub |

## Related

- [How your data is handled](terms.md)
