"""Evaluation: judges and the jobs that run them.

- ``evaluators/``: how a plan or a drive is judged. Each evaluator turns evidence
  (a Scene and a plan, or a whole episode) into metrics, events and a verdict, and
  knows nothing about how the evidence was produced. ``base/`` is their contract:
  ``Evaluator`` for one anchored input, ``EpisodeEvaluator`` for an episode.
- ``recording`` and ``runner``: share cases and stream scores from memory or disk.
  ``reporting`` builds the default report. Jobs can consume the same results directly.
- ``open_loop/``: the open-loop job. It reads Scenes, asks a Driver for one plan per
  anchor (the plan never moves the ego), scores in memory and optionally records the windows
  and plans for independent evaluation.
- ``closed_loop/``: the closed-loop jobs. They drive the simulator (``sim/``) with a
  Driver, so each plan moves the ego, record the rollouts, run evaluators over them
  and report.
- ``runtime/``: what every job runs with: building the Driver, reading the evaluators'
  requirements, isolating failing batch items, result records and their identities.

Batched replay has its own rollout metrics (``sim/batched/metrics.py``) and pass rules
(``closed_loop/pass_conditions.yaml``).
"""
