"""Run the repository's generated examples supplied by verify-python.mjs."""
import contextlib
import io
import json
import math
import re
import sys
import traceback
import warnings

import matplotlib.pyplot as plt

# Figure creation, axis drawing and layout all run. Agg cannot display a desktop window.
warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
programs = json.load(sys.stdin)
failures = checks = snippets = 0

for program in programs:
    name = program["name"]
    snippets += int("/exercise-" in name)
    try:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            script = compile(program["code"], name, "exec")
            exec(script, {"__name__": "__main__"})
        for label, expected in program.get("expected", {}).items():
            match = re.search(re.escape(label) + r" ([^\s]+)", output.getvalue())
            if not match or not math.isclose(
                float(match[1]), expected, rel_tol=1e-7, abs_tol=1e-9
            ):
                raise ValueError(f"Expected {label} {expected}, saw {output.getvalue()}")
            checks += 1
        for number in plt.get_fignums():
            plt.figure(number).canvas.draw()
    except Exception:
        failures += 1
        print(f"Failure in {name}", file=sys.stderr)
        traceback.print_exc()
    finally:
        plt.close("all")

print(f"{len(programs)-snippets} scripts and {snippets} exercise snippets run")
print(f"{checks} matching numerical checks, {failures} failures")
sys.exit(1 if failures else 0)
