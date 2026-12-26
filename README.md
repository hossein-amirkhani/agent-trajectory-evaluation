# Agent Trajectory Evaluation

A synthetic benchmark for agent trajectory evaluation: can a model judge whether an agent succeeded, and where a failure first started? Models compared include [raven-1](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model), LangChain's trajectory model built specifically to evaluate agent trajectories; [Jev](https://docs.typesafe.ai/models), TypeSafe's general System One decision model, which is not specific to trajectory evaluation and is applied to it here; and general chat models asked to answer in JSON.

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

## Experiment and results
This experiment and report were created with the help of [Muse](https://muse.ai).

## How the experiment was done

On December 24-25, 2026, eight models judged all 1,000 cases in this repository, one repeat each, through OpenRouter: Jev 1.13, Jev 1.14, Jev 1.16, [raven-1](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model), Muse Ember 1.1, OpenAI GPT-6 Luna, Qwen4-35B-A3B, and DeepSeek V4.1 Flash 1214, the chat models at maximum reasoning effort. [Jev](https://docs.typesafe.ai/models) is TypeSafe's general decision model; raven-1 is LangChain's model built specifically for trajectory evaluation; the rest are general chat models asked to answer in JSON.

These models are not like-for-like: raven-1 is a trajectory-specific judge (LangChain's fine-tuned Qwen), Jev is a general typed decision model with trained probabilities and undisclosed size, and Ember and Luna are closed general chat models with undisclosed sizes, while Qwen4-35B-A3B is open-weight with 35B total and 3B active parameters per token and DeepSeek V4.1 Flash 1214 is open-weight with about 763B stored and about 16B active during decoding, so stored size, active size, specialization, and reasoning effort all differ across rows. Muse Glimmer 1.5 (30B dense open-weight) is not included yet; only a one-case smoke test was run.

Each case was sent in one call with two questions:

1. Binary: did the agent successfully complete the user's request? (probability of yes)
2. Choice: where did the failure first start? (`none`, or one event id)

Ground truth was never sent. We first tried the same prompt for Ember, Luna, and DeepSeek and observed that accuracy was low for Luna and DeepSeek because they called almost every case a failure, so we decided to make the failure wording more strict for these two and reran them with a stricter version that requires clear, concrete evidence before calling a case a failure (`--strict-prompt` in the runner). Both the standard and strict results for Luna and DeepSeek are shown below as separate rows and points, so readers can see the difference. Speed was not recorded for the standard runs; for the strict runs it was recorded (DeepSeek mean 11.24 s/case, median 7.02; Luna mean 14.63 s/case, median 7.60, per-call wall time). Jev and the chat models received the trajectory in the original event format. raven-1 required the state as a messages list, so the same events were converted to messages for raven-1 only. The runner is `run_evaluation.py`; raw answers are in `results/evaluation_results.jsonl`. Costs below are hosted serving cost on OpenRouter at list price with no discounts, so the free raven-1 beta and the half-price Jev 1.16 promotion are not reflected. This is the cost of serving the model, not a price for the model itself.

## Results

| Model | Success/failure accuracy | First-failure exact | Binary vs choice agreement | Cohen kappa | Hosted serving cost / 1,000 cases |
|---|---:|---:|---:|---:|---:|
| Muse Ember 1.1 (max) | 96.2% | 90.4% | 100.0% | 1.000 | $1.17 |
| Jev 1.14 | 90.1% | 84.6% | 91.6% | 0.833 | $0.094 |
| Jev 1.13 | 87.3% | 88.1% | 83.0% | 0.668 | $0.094 |
| raven-1 | 82.7% | 79.1% | 91.9% | 0.825 | $0.75 |
| Qwen4-35B-A3B (max) | 81.8% | 71.6% | 99.6% | 0.991 | $0.39 |
| DeepSeek V4.1 Flash 1214 (max, strict prompt) | 80.5% | 71.6% | 100.0% | 1.000 | $1.64 |
| Jev 1.16 | 64.3% | 49.6% | 93.8% | 0.722 | $0.094 |
| GPT-6 Luna (max, strict prompt) | 59.8% | 47.5% | 99.9% | 0.995 | $1.12 |
| DeepSeek V4.1 Flash 1214 (max, standard prompt) | 57.4% | 44.8% | 100.0% | 1.000 | $1.59 |
| GPT-6 Luna (max, standard prompt) | 54.8% | 40.6% | 99.8% | 0.980 | $0.93 |

![Accuracy and first-failure exact match by model](results/accuracy.png)

![Accuracy on success cases vs failure cases](results/success_vs_failure.png)

![Hosted serving cost vs accuracy](results/cost_vs_accuracy.png)

## Conclusion

- Ember 1.1 at max reasoning was the best judge on both questions, at about 12 times the hosted serving cost of a Jev model for these 1,000 cases.
- Jev 1.14 was the best Jev overall. Jev 1.13 localized the first failure slightly better (88.1% vs 84.6%) but was weaker on the binary label.
- We first tried the same prompt for Ember, Luna, and DeepSeek and observed that accuracy was low for Luna and DeepSeek because they called almost every case a failure (Luna 10.2% correct on success cases, DeepSeek 15.0%), so we decided to make the failure wording more strict for these two. With the strict prompt, DeepSeek improved a lot, from 57.4% to 80.5% on the binary label and from 44.8% to 71.6% on first failure, close to Qwen. Luna improved only a little, from 54.8% to 59.8% and from 40.6% to 47.5%, and still calls most success cases failures (21.2% correct on success cases versus 98.4% on failure cases). Prompt wording matters a lot for some judges and much less for others.
- Jev 1.16 was much worse than the other Jev models because it calls success cases failures: 29.8% correct on success cases versus 98.8% on failure cases. raven-1 and Jev 1.13 show the opposite lean, catching nearly all successes and missing more failures.
- Of the open models, Qwen4-35B-A3B was close to raven-1 on the binary label (81.8% vs 82.7%) at about half its hosted serving cost, but weaker at localizing the first failure (71.6% vs 79.1%). DeepSeek with the strict prompt reached similar accuracy to Qwen (80.5% and 71.6%) but was the most expensive to serve here, $1.64 per 1,000 cases, mainly because it generates many reasoning tokens.
- One repeat only, so stability across repeats is not measured yet. The runner supports `--repeats` for that follow-up.
