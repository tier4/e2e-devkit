"""What every evaluation job runs with.

- ``construction``: building the Driver and reading the evaluators' requirements.
- ``bisect``: isolating the failing items of a batch.
- ``artifacts``: the JSON encoding results are written in.
- ``inference_identity`` and ``scoring_identity``: the identities a result carries of the model
  integration and of the scoring.
"""
