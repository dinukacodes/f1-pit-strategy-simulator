"""Compare two JSON files numerically (floats to a relative tolerance).

Used by CI: re-exported notebook results differ from the committed file only in the
last bits of some floats across CPUs/BLAS builds, so a byte diff is too strict.
Usage: python tools/ci/compare_json.py committed.json fresh.json [rtol]
"""
import json
import math
import sys


def walk(a, b, path, rtol, errs):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            errs.append("%s: keys differ %s" % (path, sorted(set(a) ^ set(b))))
        for k in set(a) & set(b):
            walk(a[k], b[k], path + "/" + str(k), rtol, errs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            errs.append("%s: length %d vs %d" % (path, len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), rtol, errs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12):
            errs.append("%s: %r vs %r" % (path, a, b))
    elif a != b:
        errs.append("%s: %r vs %r" % (path, a, b))


if __name__ == "__main__":
    a, b = (json.load(open(f)) for f in sys.argv[1:3])
    rtol = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-9
    errs = []
    walk(a, b, "", rtol, errs)
    for e in errs[:50]:
        print("DIFF", e)
    print("%d differences beyond rtol=%g" % (len(errs), rtol))
    sys.exit(1 if errs else 0)
