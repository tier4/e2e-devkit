"""Closed-loop yielding: who passes a shared spot first, and with how much time to spare.

The measurement is the generic conflict kernel (``contacts.conflict``);
this package holds what is yielding-specific: the lines and the verdict
(``verdict``), the episode evaluator (``evaluator``) and the picking of a
scene's targets on the recorded drive (``targets``).

Not ``behavior.yield_progress``: that open-loop evaluator scores one planned
trajectory per frame; this package judges a whole executed closed-loop episode.
"""
