"""Profiler accounting must not double-count nested calls or leak patches."""
import pytest
from tools.benchmark_sampling_pairs import WallProbe


def test_nested_probe_excludes_children():
    ticks = iter([0., 1., 3., 5.])
    probe = WallProbe(clock=lambda: next(ticks))
    inner = probe.wrap('child', lambda: 42)
    assert probe.wrap('parent', inner)() == 42
    assert probe.rows['parent'] == {'calls': 1, 'inclusive_s': 5., 'exclusive_s': 3.}
    assert probe.rows['child'] == {'calls': 1, 'inclusive_s': 2., 'exclusive_s': 2.}
    assert not probe.stack


def test_probe_restores_inherited_method_after_failure():
    class Target:
        def run(self):
            raise ValueError('expected')
    target = Target()
    with pytest.raises(ValueError, match='expected'):
        with WallProbe().patch([(target, 'run', 'run')]):
            target.run()
    assert 'run' not in vars(target)
    assert target.run.__func__ is Target.run
