"""Capture termination and caller-owned GC settings survive all exits."""
import gc
import pytest

from pydyn.dynamics._capture_guard import capture_guard


@pytest.mark.parametrize('enabled', (True, False))
@pytest.mark.parametrize('failure', ('none', 'begin', 'body', 'end'))
def test_capture_guard_restores_caller_gc_state(enabled, failure):
    previous = gc.isenabled()
    events = []

    class Graph:
        def begin(self):
            events.append('begin')
            if failure == 'begin':
                raise ValueError('begin failed')

        def end(self):
            events.append('end')
            if failure in ('body', 'end'):
                raise ValueError('end failed')

    def run():
        with capture_guard(Graph()):
            if failure == 'body':
                raise RuntimeError('original body failed')

    try:
        (gc.enable if enabled else gc.disable)()
        if failure == 'none':
            run()
        else:
            expected = RuntimeError if failure == 'body' else ValueError
            with pytest.raises(expected, match='original body' if failure == 'body' else failure):
                run()
        assert gc.isenabled() == enabled
        assert events == (['begin'] if failure == 'begin' else ['begin', 'end'])
    finally:
        (gc.enable if previous else gc.disable)()
