"""Run the pyGAS workflow and analysis CLI from the legacy entry points."""
from ._compat import load


def main():
    return load("pygas.entrypoints.cli").main()

if __name__ == "__main__":
    raise SystemExit(main())
