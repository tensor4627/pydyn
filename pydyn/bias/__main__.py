"""Forward the legacy PyDyn sampling commands to the external pyGAS CLI."""

from . import _load_pygas


def main():
    return _load_pygas("pygas.entrypoints.cli").main()


if __name__ == "__main__":
    raise SystemExit(main())
