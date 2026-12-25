# Experiment: five judge models on 1,000 trajectories

This experiment and report were created with the help of [Muse](https://muse.ai).

## How the experiment was done

On December 24, 2026, five models judged all 1,000 cases in this repository, one repeat each, through OpenRouter: Jev 1.13, Jev 1.14, Jev 1.16, [raven-1](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model), and Muse Ember 1.1 at maximum reasoning effort. [Jev](https://docs.typesafe.ai/models) is TypeSafe's general decision model; raven-1 is LangChain's model built specifically for trajectory evaluation; Ember is a general chat model asked to answer in JSON.

Each case was sent in one call with two questions:

1. Binary: did the agent successfully complete the user's request? (probability of yes)
2. Choice: where did the failure first start? (`none`, or one event id)

Ground truth was never sent. Jev and Ember received the trajectory in the original event format. raven-1 required the state as a messages list, so the same events were converted to messages for raven-1 only. The runner is `run_jev.py`; raw answers are in `results/jev_results.jsonl`. Costs below are list price with no discounts, so the free raven-1 beta and the half-price Jev 1.16 promotion are not reflected.

## Results

| Model | Success/failure accuracy | First-failure exact | Binary vs choice agreement | Cohen kappa | Corr(P(success), P(none)) | List cost / 1,000 cases |
|---|---:|---:|---:|---:|---:|---:|
| Muse Ember 1.1 (max) | 96.2% | 90.4% | 100.0% | 1.000 | 1.000 | $1.17 |
| Jev 1.14 | 90.1% | 84.6% | 91.6% | 0.833 | 0.951 | $0.094 |
| Jev 1.13 | 87.3% | 88.1% | 83.0% | 0.668 | 0.864 | $0.094 |
| raven-1 | 82.7% | 79.1% | 91.9% | 0.825 | 0.890 | $0.75 |
| Jev 1.16 | 64.3% | 49.6% | 93.8% | 0.722 | 0.931 | $0.094 |

![Accuracy and first-failure exact match by model](results/accuracy.png)

![Accuracy on success cases vs failure cases](results/success_vs_failure.png)

![List-price cost vs accuracy](results/cost_vs_accuracy.png)

## Conclusion

- Ember 1.1 at max reasoning was the best judge on both questions, at about 12 times the list cost of a Jev model for these 1,000 cases.
- Jev 1.14 was the best Jev overall. Jev 1.13 localized the first failure slightly better (88.1% vs 84.6%) but was weaker on the binary label.
- Jev 1.16 was much worse because it calls success cases failures: 29.8% correct on success cases versus 98.8% on failure cases. raven-1 and Jev 1.13 show the opposite lean, catching nearly all successes and missing more failures.
- The two answers in one call are strongly connected, as expected since they share one prompt: correlation between P(success) and P(none) was 0.86 to 0.95 for Jev and raven-1. Ember returned P(none) equal to P(success), so its correlation is 1.000 by construction.
- One repeat only, so stability across repeats is not measured yet. The runner supports `--repeats` for that follow-up.
