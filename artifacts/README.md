# artifacts layout

Research-only local outputs. Prefer this layout for new runs.

```text
artifacts/
  datasets/                 # compiled training tensors (.pt)
  raw/                      # raw synthetic patient JSON cohorts
    msp-v-10000/
  experiments/              # one folder per experiment.name
    temporal-baseline-v01/
      observation/          # MWM-O weights + evaluation
      dynamics/             # MWM-D weights + evaluation
      meta/                 # status / resolved config
  benchmarks/               # independent evaluation JSON reports
  .algorithm-jobs/          # Studio job queue (internal)
```

## Logical ids

Studio and reports keep stable ids:

- `mwm-o-<experiment.name>` → `experiments/<name>/observation`
- `mwm-d-<experiment.name>` → `experiments/<name>/dynamics`

Legacy flat folders `artifacts/mwm-o-*` / `artifacts/mwm-d-*` are still discovered if present.

## Data paths

- Generate: `artifacts/raw/msp-v-10000`
- Compile once: `artifacts/datasets/msp-v-10000.pt`
