"""python -m simulator {blocks,segments,times,sumo,all} [--line L] [--max-events N]"""
import argparse
import sys

from . import config


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m simulator", description="Simulator steps 1 to 4.")
    p.add_argument("step", choices=["blocks", "segments", "times", "sumo", "all"])
    p.add_argument("--line", default=None, help="line name (default: sim.yaml)")
    p.add_argument("--max-events", type=int, default=None,
                   help="stop the events reader after N events (0: do not read events); for checks only")
    args = p.parse_args(argv)
    cfg = config.load(args.line)
    if args.max_events is not None:
        cfg["max_events"] = args.max_events
    steps = ["blocks", "segments", "times", "sumo"] if args.step == "all" else [args.step]
    for s in steps:
        print("step %s, line %s" % (s, cfg["line"]), flush=True)
        if s == "blocks":
            from . import blocks
            blocks.run(cfg)
        elif s == "segments":
            from . import segments
            segments.run(cfg)
        elif s == "times":
            from . import times
            times.run(cfg)
        else:
            from . import sumo_run
            sumo_run.run_step4(cfg)
    print("done; outputs in %s" % cfg["line_dir"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
