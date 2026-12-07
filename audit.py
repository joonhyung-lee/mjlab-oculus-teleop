"""Replay audit for recorded demonstrations.

python audit.py example DIR                  record one scripted YAM cube lift through the Quest session loop
python audit.py check DIR [--episode N]      headless verdict; exit 0 only if outcome and trajectory reproduce
python audit.py corrupt DIR OUT --delay K    copy with the gripper command lagged K frames
python audit.py corrupt DIR OUT --achieved   copy with the commanded pose replaced by the achieved ee_pos, ee_rot6d
python audit.py calibrate DIR [--runs 3]     clean replays (fresh processes, then jittered): largest error per signal
python audit.py view DIR [--episode N]       Viser: both executions on one timeline, jump to the first divergence
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("example", "check", "corrupt", "calibrate", "view"))
    parser.add_argument("dir")
    parser.add_argument("out", nargs="?")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--delay", type=int)
    parser.add_argument("--achieved", action="store_true")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="check: print max errors as JSON (used by calibrate)")
    args = parser.parse_args()

    from octeleop import audit

    if args.command == "example":
        audit.record_example(args.dir)
        print(f"Recorded {args.dir}. Next: python audit.py check {args.dir}")
    elif args.command == "corrupt":
        if not args.out or (args.delay is None) == (not args.achieved):
            parser.error("corrupt needs OUT and exactly one of --delay K / --achieved")
        audit.corrupt(args.dir, args.out, "achieved" if args.achieved else "delay", args.delay)
        print(f"Wrote {args.out}; the reference trace is unchanged.")
    elif args.command == "calibrate":
        runs = [
            json.loads(
                subprocess.run(
                    [sys.executable, __file__, "check", args.dir, "--episode", str(args.episode), "--json"],
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.splitlines()[-1]
            )
            for _ in range(args.runs)
        ]
        jittered = audit.calibrate(args.dir, args.episode, args.runs)
        print(
            f"signal         exact x{args.runs} (fresh processes)  jittered x{args.runs} (qpos std {audit.JITTER})  tolerance"
        )
        for key in audit.SIGNALS:
            exact = max(r[key] for r in runs)
            print(f"{key:14s} {exact:<30.3g} {jittered[key]:<34.3g} {audit.TOL[key]}")
    else:
        report, ref, rep = audit.audit(args.dir, args.episode)
        if args.json:
            print(json.dumps(report.max_error))
            return
        print(report.text())
        if args.command == "view":
            audit.view(report, ref, rep, json.loads((Path(args.dir) / "meta/replay/info.json").read_text())["robot"])
        sys.exit(0 if report.verdict == "REPRODUCED" else 1)


if __name__ == "__main__":
    main()
