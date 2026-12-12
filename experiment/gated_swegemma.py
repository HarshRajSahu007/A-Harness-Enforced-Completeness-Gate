"""Run the swegemma CLI with the completeness gate installed.

Usage is identical to `swegemma ...`; run_matrix.py sets the GATE_* variables.

    GATE_ARM=V GATE_LOG_DIR=... python gated_swegemma.py eval --tasks ... --results-dir ...
"""
import sys
from importlib.metadata import entry_points

import gate_hook


def swegemma_main():
    eps = entry_points()
    scripts = eps.select(group="console_scripts") if hasattr(eps, "select") else eps.get("console_scripts", [])
    for ep in scripts:
        if ep.name == "swegemma":
            return ep.load()
    raise SystemExit("the `swegemma` console script is not installed in this environment")


if __name__ == "__main__":
    cls = gate_hook.install()
    print(f"[gate] arm={gate_hook.arm()} patched {cls.__module__}.{cls.__name__}.create_tools "
          f"(call counter: {cls._gate_counter_attr or 'not found'})", file=sys.stderr)
    main = swegemma_main()
    sys.argv = ["swegemma"] + sys.argv[1:]
    sys.exit(main())
