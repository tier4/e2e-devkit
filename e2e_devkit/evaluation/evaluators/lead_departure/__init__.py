"""Closed-loop set-off behind a lead vehicle: does the ego wait for the lead, and follow it in time?

``evaluator`` judges a whole executed closed-loop episode against the time the lead
vehicle set off in the recording.

Not ``behavior.departure``: that open-loop evaluator scores one planned trajectory per
frame on how far it moves, without looking at a lead vehicle.
"""
