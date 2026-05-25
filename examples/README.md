# Examples

`toy_claim.csv` is a small deployment-claim dataset with:

- benchmark evidence: `score_bin`, `predicted_label`, `confidence`
- deployment action: `deployment_action`
- candidate probes: `robustness_score`, `calibration_family`

Run:

```bash
benchcert audit toy_claim.csv \
  --evidence score_bin,predicted_label \
  --action deployment_action \
  --out ../reports/toy-audit
```

Then:

```bash
benchcert complete toy_claim.csv \
  --evidence score_bin,predicted_label \
  --action deployment_action \
  --probes robustness_score,calibration_family \
  --costs 2,1 \
  --out ../reports/toy-completion
```

