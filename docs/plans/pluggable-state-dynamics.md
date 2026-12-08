# State and dynamics plugins (research only)

ALG-005: latent partition helper; no clinical semantics claimed without auxiliary labels.
ALG-006: coupled multi-scale residual dynamics, registered as multiscale; train with scripts/train_dynamics.py --dynamics multiscale and the existing observation/data/output arguments. Default scales 7/30/180 days are experimental. Existing defaults unchanged.
ALG-007: diagonal Gaussian transition primitive with likelihood, not full RSSM; not registered in MSE-only training to avoid untrained variance.
ALG-008: hybrid ODE and explicit event jump primitive; not registered until event alignment and training supervision are available. Interval treatment is not an event.
Tests: pytest tests/test_multiscale_dynamics.py -v. No clinical validation. Studio/API and downstream checkpoint compatibility require further work.
