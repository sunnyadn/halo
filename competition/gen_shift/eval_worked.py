"""eval.py with skill tz_worked registered (plan.md Addendum 6). eval.py itself is unchanged."""
import sys

import eval as E  # noqa: E402

if __name__ == "__main__":
    if "--skill" not in sys.argv:
        sys.argv += ["--skill", "tz_worked"]
    E.main()
