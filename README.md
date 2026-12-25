# Raven-1 vs Jev: Agent Trajectory Evaluation

A synthetic benchmark for comparing two different kinds of models on agent trajectory evaluation: [raven-1](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model), LangChain's trajectory model built specifically to evaluate agent trajectories, and [Jev](https://docs.typesafe.ai/models), TypeSafe's general System One decision model, which is not specific to trajectory evaluation and is applied to it here.

This dataset and repository were created with the help of [Muse](https://muse.ai).

## The task

Given one full trajectory, a judge must answer two things:

1. Did the agent succeed or fail? (binary label)
2. If it failed, where did the failure start? (first failure event and field)

## The data

`customer_agent_trajectories_1000.json` contains 1,000 simulated cases. Each case is a complete trajectory of a customer-support agent system: the user request, the harness assembling context, each LLM turn (reasoning plus its tool call or response), harness tool execution, tool results, and the final answer. Ground truth gives the outcome, the expected resolution, and for failures the stage, first failure event, and exact field.

| Dimension | Distribution |
|---|---|
| Outcome | 500 success / 500 failure |
| Language | English 334, Spanish 333, Arabic 333 |
| Turn type | 400 single-turn / 600 multi-turn |
| Domain | 10 domains, 100 cases each, 50/50 outcome in each |
| Failure stage | 12 stages, 36-47 cases each |

Failure stages cover the whole pipeline: context retrieval, context assembly, intent and language understanding, policy check, tool selection, tool arguments, tool-result handling, state tracking, confirmation, response generation, and escalation.

## How it was generated

Everything was generated from scratch with a seeded program (`generate_dataset.py`): fictional companies, customers, references, and amounts. No existing dataset was used, so judge models cannot have memorized these cases. Cases are built from balanced strata (domain, language, turn type, outcome), with intents restricted to objects they can plausibly act on. Failures are injected at one exact event and then propagated, so later tool calls, results, and the final answer reflect the first failure instead of silently recovering.

## Quality checks

All 1,000 cases were audited programmatically as a trajectory evaluator would: event-sequence grammar, actor attribution (the model emits tool calls, the harness only executes them), tool availability, consistency of amounts, dates, references, and customer state across world, context, tool calls, and final answer, confirmation numbers only when a tool issued them, follow-up corrections actually applied in successful cases, and every failure label pointing at the real first failure event and field. Issues found in earlier drafts were fixed in the generator and the data regenerated.

## Limitations

These are templated simulations with a fixed event grammar and explicit amounts and dates. They test judge mechanics and failure localization, not the messiness of real trajectories. Channels include email (threaded exchange) and voice transcript (transcribed call) alongside chat and in-app.

## Results

Five judge models (Jev 1.13, 1.14, 1.16, raven-1, Muse Ember 1.1 at max reasoning) were run on all 1,000 cases on December 24, 2026. See [RESULTS.md](RESULTS.md) for the setup, results, and conclusion, and `run_jev.py` for the runner.
