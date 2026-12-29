"""CLI for the Python wrapper: `python3 -m jepa_neuralese.cli verify`."""
import json
import sys

from . import claim_checks, load_telemetry


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "verify":
        path = sys.argv[2] if len(sys.argv) > 2 else None
        d = load_telemetry(path)
        print("schema:", d["schema_version"])
        for name, task in d["tasks"].items():
            print(f"[{name}] wall_clock_ms={task['wall_clock_ms']:.1f}")
            for k, v in sorted(task["metrics"].items()):
                print(f"  {k:<34} {v:.6f}")
        checks = claim_checks(path)
        failed = [k for k, ok in checks.items() if not ok]
        for k, ok in checks.items():
            print(f"  {k:<34} {'PASS' if ok else 'FAIL'}")
        if failed:
            print("FAILED:", ", ".join(failed))
            return 2
    elif cmd == "json":
        print(json.dumps(load_telemetry(), indent=2))
    else:
        print("usage: python3 -m jepa_neuralese.cli verify|json [telemetry.json]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
