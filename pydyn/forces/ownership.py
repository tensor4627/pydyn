"""Explicit component ownership without optional integration imports."""


def distinct_evaluators(evaluators):
    """Identity-deduplicated routes in first-use order."""
    return tuple({id(item): item for item in evaluators if item is not None}.values())


def component_evaluators(component):
    """Read declared ownership, then a legacy single evaluator attribute.

    force_evaluators() must be a pure query returning an iterable. An explicit
    empty iterable is supported; None is not an empty declaration.
    """
    method = getattr(component, 'force_evaluators', None)
    declared = () if method is None else method()
    if declared is None or isinstance(declared, (str, bytes)):
        raise TypeError('force_evaluators() must return an iterable, not None')
    try:
        declared = tuple(declared)
    except TypeError as error:
        raise TypeError('force_evaluators() must return an iterable') from error
    if any(item is None or not callable(getattr(item, 'compute', None)) for item in declared):
        raise TypeError('force_evaluators() must contain evaluator objects')
    return distinct_evaluators((*declared, getattr(component, 'force_evaluator', None)))
