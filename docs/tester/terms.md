# How your data is handled in the alpha

> Last updated: 2026-11-03

What uli stores while you test it, who can read it, and when it is deleted. Read this before you upload anything; if a line does not suit your data, do not upload that data.

## Plain summary

The alpha runs on one Mac that the operator, Wisdom Okechukwu, rents and controls. Your training data stays on that Mac only while your job runs and is deleted when the job ends, except a system message your rows share, which stays with your trained model. The operator can read data on that Mac while it is there. Only upload data you are allowed to share on those terms.

## What is stored, and for how long

| What | Where | Kept until |
|---|---|---|
| Your training file | The hub and the training node, both on the rented Mac | The job ends (succeeded, failed or cancelled). Both ends delete it and the job record says `dataDeleted` |
| Training checkpoints | The hub | The job ends |
| Your trained model (the adapter) | The hub and the node that serves it | The end of the alpha, or sooner when you ask |
| The system message your rows share, if they share one | The hub, in your job record and with your trained model, which adds it to every chat to that model that brings no system message of its own | The end of the alpha, or sooner when you ask |
| Your job record (name, settings, progress, eval results, the shared system message) | The hub | The end of the alpha, or sooner when you ask |
| Your tester key | Not stored. The hub keeps only a SHA-256 of it | You or the operator revoke it |
| Your chat messages | Forwarded by the hub to the node and answered; the hub keeps no copy | Not stored by the hub |
| Usage counts and timings | The hub: how many jobs, examples, tokens and requests, how long they took, and grading scores. Never the content of your data, prompts or answers | The end of the alpha |

## Who can read it

- You, through your own key. Other testers cannot see your jobs, models or chats; the hub answers them as if your work did not exist.
- The operator, who runs the Mac and the hub. This alpha does not protect your data from the person running the machine.
- No one else. The alpha does not run on other people's Macs. If that changes, you will be asked first.

## Deleting your data

Ask by email at any time, and your adapters, job records and key are deleted from the hub and the node. Training data is already gone once each job ends.

## Related

- [Quickstart](quickstart.md)
