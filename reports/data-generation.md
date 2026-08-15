# Data Generation

## Source

- Processed source: `..\data\processed\bank_marketing_processed.csv`
- Synthetic events: 41188
- Seed: 42

## Hypotheses

- `duration` is excluded before decisioning because it is post-contact leakage.
- Offers are synthetic and intentionally generic.
- Rewards are probabilistic and delayed to emulate real campaign feedback.
- Segments are operational and synthetic, not protected attributes.

## Generated Files

- `data/synthetic_enrichment/offer_catalog.csv`
- `data/synthetic_enrichment/offer_events.csv`
- `data/synthetic_enrichment/delayed_rewards.csv`

## Risks and Limitations

- Synthetic rewards are useful for MLOps validation, not production claims.
- Final business conclusions must be revisited with the real Kaggle extract and
  professor-approved assumptions.
- Sensitive decisions require human approval and suitability review.
