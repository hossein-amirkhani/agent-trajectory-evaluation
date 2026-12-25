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

On December 24, 2026, six models judged all 1,000 cases in this repository, one repeat each, through OpenRouter: Jev 1.13, Jev 1.14, Jev 1.16, [raven-1](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model), Muse Ember 1.1 at maximum reasoning effort, and OpenAI GPT-6 Luna at maximum reasoning effort (a comparable small model Meta compared Ember 1.1 against). [Jev](https://docs.typesafe.ai/models) is TypeSafe's general decision model; raven-1 is LangChain's model built specifically for trajectory evaluation; Ember and Luna are general chat models asked to answer in JSON.

Each case was sent in one call with two questions:

1. Binary: did the agent successfully complete the user's request? (probability of yes)
2. Choice: where did the failure first start? (`none`, or one event id)

Ground truth was never sent. Jev, Ember, and Luna received the trajectory in the original event format. raven-1 required the state as a messages list, so the same events were converted to messages for raven-1 only. The runner is `run_evaluation.py`; raw answers are in `results/evaluation_results.jsonl`. Costs below are list price with no discounts, so the free raven-1 beta and the half-price Jev 1.16 promotion are not reflected.

## Results

| Model | Success/failure accuracy | First-failure exact | Binary vs choice agreement | Cohen kappa | Corr(P(success), P(none)) | List cost / 1,000 cases |
|---|---:|---:|---:|---:|---:|---:|
| Muse Ember 1.1 (max) | 96.2% | 90.4% | 100.0% | 1.000 | 1.000 | $1.17 |
| Jev 1.14 | 90.1% | 84.6% | 91.6% | 0.833 | 0.951 | $0.094 |
| Jev 1.13 | 87.3% | 88.1% | 83.0% | 0.668 | 0.864 | $0.094 |
| raven-1 | 82.7% | 79.1% | 91.9% | 0.825 | 0.890 | $0.75 |
| Jev 1.16 | 64.3% | 49.6% | 93.8% | 0.722 | 0.931 | $0.094 |
| GPT-6 Luna (max) | 54.8% | 40.6% | 99.8% | 0.980 | 0.961 | $0.93 |

![Accuracy and first-failure exact match by model](results/accuracy.png)

![Accuracy on success cases vs failure cases](results/success_vs_failure.png)

![List-price cost vs accuracy](results/cost_vs_accuracy.png)

## Conclusion

- Ember 1.1 at max reasoning was the best judge on both questions, at about 12 times the list cost of a Jev model for these 1,000 cases.
- Jev 1.14 was the best Jev overall. Jev 1.13 localized the first failure slightly better (88.1% vs 84.6%) but was weaker on the binary label.
- Jev 1.16 was much worse because it calls success cases failures: 29.8% correct on success cases versus 98.8% on failure cases. GPT-6 Luna was worst overall with the same lean, stronger: 10.2% correct on success cases versus 99.4% on failure cases, at $0.93 list cost. raven-1 and Jev 1.13 show the opposite lean, catching nearly all successes and missing more failures.
- The two answers in one call are strongly connected, as expected since they share one prompt: correlation between P(success) and P(none) was 0.86 to 0.96. Ember returned P(none) equal to P(success), so its correlation is 1.000 by construction; Luna was nearly as consistent (99.8% agreement) while being mostly wrong on success cases.
- One repeat only, so stability across repeats is not measured yet. The runner supports `--repeats` for that follow-up.
