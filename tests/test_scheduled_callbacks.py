"""Public callback scheduling has the same semantics in generic/prepared MD."""
import pytest
from pydyn.observers import CallbackObserver, scheduled_interval
from tests.test_prepared_execution import make


@pytest.mark.parametrize('prepared', [False, True])
def test_attach_order_and_global_intervals_across_runs(prepared):
    events = []

    class Hook:
        def after_step(self, sim):
            events.append(('commit', sim.step_count))

    sim = make(hooks=[Hook()])
    sim.attach(lambda s: events.append(('two', s.step_count)), interval=2)
    sim.attach(lambda s: events.append(('three', s.step_count)), interval=3)
    if prepared:
        sim.prepare()
    assert events == []  # No implicit observation at initialization/step zero.
    sim.run(3)
    sim.run(2)
    sim.step()
    assert events == [
        ('commit', 1), ('commit', 2), ('two', 2),
        ('commit', 3), ('three', 3), ('commit', 4), ('two', 4),
        ('commit', 5), ('commit', 6), ('two', 6), ('three', 6),
    ]


@pytest.mark.parametrize('interval,error', [(0, ValueError), (-1, ValueError),
                                            (True, TypeError), (1.5, TypeError)])
def test_attach_rejects_invalid_schedule_without_registration(interval, error):
    sim = make()
    with pytest.raises(error, match='interval'):
        sim.attach(lambda s: None, interval=interval)
    assert sim.observers == []


def test_attach_requires_callable():
    sim = make()
    with pytest.raises(TypeError, match='callable'):
        sim.attach(None)
    assert sim.observers == []


@pytest.mark.parametrize('edit', ['interval', 'callback', 'observe', 'register'])
def test_prepared_registration_changes_require_prepare(edit):
    sim = make()
    calls = []
    registration = sim.attach(lambda s: calls.append(s.step_count), interval=2)
    sim.prepare()
    if edit == 'interval':
        registration.interval = 1
    elif edit == 'callback':
        registration.callback = lambda s: calls.append(-s.step_count)
    elif edit == 'observe':
        registration.observe = lambda s: calls.append(100)
    else:
        sim.attach(lambda s: None)
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(1)
    assert sim.step_count == 0 and calls == []
    sim.prepare()
    sim.run(2)
    assert calls


def test_callback_structure_edit_stops_before_next_observer():
    sim = make()
    calls = []
    sim.attach(lambda s: setattr(s, 'dt', .1), interval=2)
    sim.attach(lambda s: calls.append(s.step_count), interval=2)
    sim.prepare()
    with pytest.raises(RuntimeError, match='prepare'):
        sim.run(5)
    assert sim.step_count == 2 and calls == []


def test_opaque_observer_is_not_skipped_by_interval_attribute():
    calls = []

    class Custom:
        interval = 100

        def __call__(self, sim):
            calls.append(sim.step_count)

    sim = make(observers=[Custom()])
    sim.prepare()
    sim.run(3)
    assert calls == [1, 2, 3]


def test_customized_registration_dispatch_remains_opaque(monkeypatch):
    calls = []

    def custom(self, sim):
        calls.append(sim.step_count)

    monkeypatch.setattr(CallbackObserver, '__call__', custom)
    sim = make()
    registration = sim.attach(lambda s: None, interval=100)
    assert scheduled_interval(registration) is None
    sim.run(2)
    assert calls == [1, 2]
