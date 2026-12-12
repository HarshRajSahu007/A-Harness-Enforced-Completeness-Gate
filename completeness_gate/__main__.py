"""``python -m completeness_gate check ...`` or ``python -m completeness_gate validate ...``."""

import sys

from . import checker, validate


def main() -> int:
    commands = {"check": checker.main, "validate": validate.main}
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print("usage: python -m completeness_gate {check,validate} [options]  (add -h for help)")
        return 2
    return commands[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    raise SystemExit(main())
