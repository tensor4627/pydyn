"""The native cursor never repeats a yielded or already completed node."""
import pytest


def test_boundary_acknowledgement_and_step_reset():
    module = pytest.importorskip('pydyn.dynamics._native_npt')
    program = module.ResumableProgram([],[-1,-2])
    program.begin()
    assert program.resume(0)==0 and program.position==0
    with pytest.raises(RuntimeError,match='boundary'): program.resume(0)
    with pytest.raises(RuntimeError,match='Incomplete'): program.begin()
    program.acknowledge()
    assert program.resume(0)==1 and program.position==1
    program.acknowledge()
    assert program.resume(0)==-1 and program.position==2
    program.begin()
    assert program.resume(0)==0


def test_boundary_failure_is_not_resumable():
    module = pytest.importorskip('pydyn.dynamics._native_npt')
    program = module.ResumableProgram([],[-1])
    program.begin();assert program.resume(0)==0
    program.fail()
    with pytest.raises(RuntimeError):program.acknowledge()
    with pytest.raises(RuntimeError):program.resume(0)
    with pytest.raises(RuntimeError):program.begin()
