# Experimental temporal encoder plugins

First batch: feature age, relative time attention, dual-axis encoder and soft multi-scale attention. Existing defaults unchanged. Use `scripts/train_observation.py --encoder dual_axis_transformer` or `--encoder multiscale_transformer` with the existing required CLI arguments.

Feature age is derived from visit timestamps and effective observation masks; it is not a substitute for actual per-field collection timestamps. The multi-scale plugin uses per-head soft time priors, not independently supervised disease states. Both plugins are research-only. Feature attention costs O(B*T*F²), temporal attention O(B*T²). Test with pytest tests/test_dual_axis_transformer.py. Checkpoint loading in downstream stages and Studio integration require separate validation; no claim of clinical efficacy.
