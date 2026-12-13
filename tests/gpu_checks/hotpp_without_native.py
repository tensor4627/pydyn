"""Run Flash/fast GPU regressions in a fresh process without HotPP Native CUDA."""
import os
import sys
from pathlib import Path


class BlockNative:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "hotpp.native_cuda" or fullname.startswith("hotpp.native_cuda."):
            raise AssertionError(f"Unexpected optional backend import: {fullname}")


if __name__ == "__main__":
    sys.meta_path.insert(0, BlockNative())
    os.environ["HOTPP_NATIVE_LIBRARY"] = "/nonexistent/disabled/libhotpp_native.so"
    import pytest

    suite = Path(__file__).resolve().parent
    result = pytest.main([str(suite / "hotpp_resident.py"), f"--confcutdir={suite}",
                          "-k", "not native_cuda", "-q", "--tb=short"])
    assert "hotpp.native_cuda" not in sys.modules
    raise SystemExit(result)
