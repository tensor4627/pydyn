"""Operator-owned device routes and conservative legacy compatibility checks."""


def _distinct(evaluators):
    # Evaluator equality/hash behavior is not part of the routing protocol.
    return tuple({id(e): e for e in evaluators if e is not None}.values())


def operator_evaluators(ensemble):
    """Actual force routes, in first-use operator order."""
    return _distinct(getattr(op, 'force_evaluator', None)
                     for op, _ in ensemble.op_list)


def device_evaluators(ensemble):
    """Check/invalidate actual routes, then the optional legacy ensemble route."""
    return _distinct((*operator_evaluators(ensemble),
                      getattr(ensemble, 'force_evaluator', None)))


def resident_evaluator(ensemble):
    """Resident execution binds exactly one actual operator force route."""
    evaluators = operator_evaluators(ensemble)
    if not evaluators:
        return None, 'Resident execution: no operator force evaluator'
    if len(evaluators) != 1:
        return None, ('Resident execution: different force routing '
                      '(multiple evaluators); use hybrid or Python execution')
    return evaluators[0], None
