# Offline Policy Evaluation

## Metrics

| Policy | Conversion Rate | Total Reward | Cumulative Regret | Exploration Rate |
| --- | ---: | ---: | ---: | ---: |
| static_baseline | 0.1391 | 5730 | 3123.2600 | 0.0000 |
| segment_baseline | 0.2157 | 8885 | 0.0000 | 0.5777 |
| thompson_sampling | 0.2136 | 8799 | 79.2150 | 0.5808 |
| nilos_ucb | 0.2028 | 8354 | 537.5900 | 0.5854 |

## Algorithms

- `static_baseline`: one deterministic default offer for every context.
- `segment_baseline`: deterministic mapping from synthetic segment to offer.
- `thompson_sampling`: contextual Beta-Bernoulli exploration by synthetic segment.
- `nilos_ucb`: contextual normalized optimistic UCB proxy with confidence bonus.

## Delayed Rewards

Delayed reward files are generated separately in
`data/synthetic_enrichment/delayed_rewards.csv`. Offline evaluation treats the
reward probability as known only for simulation; production promotion would wait
for observed rewards or use an approval gate.

## Golden Set

Golden set written to `..\data\golden_set\evaluation_cases.jsonl` with context, expected action, expected
reward probability, justification and acceptance criteria.
