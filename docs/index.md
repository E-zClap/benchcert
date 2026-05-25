# BenchCert

BenchCert audits whether benchmark evidence supports a deployment action.

## Core objects

- Evidence columns define the benchmark evidence map.
- The action column defines the deployment decision being claimed.
- A fiber is a set of candidates with the same or nearby evidence.
- A mixed fiber contains multiple deployment actions.
- A certifiable candidate belongs to a fiber where the action is determined.

## Commands

```bash
benchcert audit examples/toy_claim.csv \
  --evidence score_bin,predicted_label \
  --action deployment_action \
  --out reports/toy-audit
```

```bash
benchcert complete examples/toy_claim.csv \
  --evidence score_bin,predicted_label \
  --action deployment_action \
  --probes robustness_score,calibration_family \
  --costs 2,1 \
  --out reports/toy-completion
```

## Report fields

- `certifiable_fraction`: share of candidates whose deployment action is constant within the evidence fiber.
- `ambiguous_fraction`: share of candidates in mixed fibers.
- `mixed_fibers`: number of fibers containing more than one action.
- `best_benchmark_only_decision_risk`: error rate of the best majority action inside each fiber.
- `completion_gain`: certifiable-fraction increase after adding a probe.

