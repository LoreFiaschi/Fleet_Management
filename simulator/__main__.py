"""python -m simulator {blocks,segments,times,sumo,loads,energy,damage,all} [--line L] [--set KEY=VALUE]... [--tag NAME]
python -m simulator validate --schedule S.npz --instance I.h5 [--runs N] [--name NAME] [--lines L1,L2]   (steps 8 and 9, no line)
python -m simulator calibrate --lines L1,L2,... [--tag NAME] [--quantile Q] [--name NAME]   (step 10, no line)
python -m simulator plot --schedule S.npz --instance I.h5 --bus i --component C [--runs N] [--tag NAME] [--out FILE.png]
python -m simulator plot --from-csv FILE.csv [--out FILE.png]   (consistency plot of one bus and component)"""
import argparse
import os
import sys

from . import config

LINE_STEPS = ["blocks", "segments", "times", "sumo", "loads", "energy", "damage", "all"]


def validation_dir(cfg, name):
    """<out_dir>/validation/<name>."""
    return os.path.join(cfg["out_dir"], "validation", name)


def run_validate(cfg, args):
    """The step validate: simulator.montecarlo.run(cfg, schedule_path, instance_path, n_runs, out_dir) with out_dir =
    cfg["out_dir"]; montecarlo writes <out_dir>/validation/<name>/. The name is cfg["validation_name"] (--name; default
    the schedule's file stem); cfg["schedule_lines"] is the list of --lines (absent: montecarlo's default). The module
    is imported here, so the other steps need not have it."""
    if not args.schedule:
        raise SystemExit("Step validate needs --schedule PATH (.npz).")
    if not args.instance:
        raise SystemExit("Step validate needs --instance PATH (.h5).")
    for label, path in (("schedule", args.schedule), ("instance", args.instance)):
        if not os.path.isfile(path):
            raise SystemExit("The %s file does not exist: %s" % (label, path))
    n_runs = int(args.runs) if args.runs is not None else int(cfg["n_runs"])
    if n_runs < 1:
        raise SystemExit("Option --runs must be at least 1, got %d." % n_runs)
    epsilon = args.epsilon if args.epsilon is not None else cfg.get("epsilon")
    if epsilon is not None and not 0.0 < float(epsilon) < 1.0:
        raise SystemExit("Option --epsilon must be in (0, 1), got %r." % (epsilon,))
    name = args.name or os.path.splitext(os.path.basename(args.schedule))[0] + ("_" + args.tag if args.tag else "")
    cfg["validation_name"] = name
    if args.lines:
        cfg["schedule_lines"] = [x.strip() for x in args.lines.split(",") if x.strip()]
    from . import montecarlo
    return montecarlo.run(cfg, args.schedule, args.instance, n_runs, cfg["out_dir"], epsilon=epsilon), validation_dir(cfg, name)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m simulator", description="Simulator steps 1 to 10.")
    p.add_argument("step", choices=LINE_STEPS + ["validate", "calibrate", "plot"])
    p.add_argument("--line", default=None, help="line name (default: sim.yaml); '-' or none for validate")
    p.add_argument("--max-events", type=int, default=None,
                   help="stop the events reader after N events (0: do not read events); for checks only")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a key of sim.yaml, also a dotted path such as vehicles.MAN_18_E.gear_ratio; "
                        "the value is read as YAML; repeatable")
    p.add_argument("--tag", default=None,
                   help="write into the folder line<L>_<NAME>; earlier outputs missing there are read from line<L>; "
                        "validate: read damage.csv from line<L>_<NAME> (else line<L>), write validation/<name>_<NAME>")
    p.add_argument("--schedule", default=None, help="validate: the schedule (.npz)")
    p.add_argument("--instance", default=None, help="validate: the instance of the schedule (.h5)")
    p.add_argument("--runs", type=int, default=None, help="validate: repetitions of step 8 (default: n_runs of sim.yaml)")
    p.add_argument("--epsilon", type=float, default=None,
                   help="validate: risk level epsilon of the validator, for every kind (default: the epsilon of each "
                        "cell of the instance; also the key epsilon of sim.yaml)")
    p.add_argument("--lines", default=None, help="validate: line names of the schedule's missions, in order, "
                                                 "separated by commas (default: montecarlo's choice); "
                                                 "calibrate: the lines of the calibration")
    p.add_argument("--name", default=None, help="validate: name of the folder validation/<NAME> (default: the "
                                                "schedule's file name without extension); calibrate: name of "
                                                "calibration/<NAME> (default: the lines joined by '-', then the tag)")
    p.add_argument("--quantile", type=float, default=0.9, help="calibrate: level of the quantile (default 0.9)")
    p.add_argument("--bus", type=int, default=None, help="plot: index of the bus (1-based, as in failures.csv)")
    p.add_argument("--component", default=None,
                   help="plot: component name as in the instance (Battery, Inverter, 'Tires steer', ...)")
    p.add_argument("--out", default=None,
                   help="plot: the PNG (a path ending in .png) or a folder; default <out_dir>/validation/<name>[_<TAG>]/plots/")
    p.add_argument("--from-csv", dest="from_csv", default=None,
                   help="plot: draw the PNG from a CSV written by an earlier plot (no schedule, no instance needed)")
    args = p.parse_args(argv)
    line = None if args.line in (None, "-") else args.line
    if args.step == "plot":
        from . import plot
        if args.from_csv:
            print("step plot (from csv)", flush=True)
            print("done; figure %s" % plot.run_from_csv(args.from_csv, args.out))
            return 0
        if not (args.schedule and args.instance and args.bus and args.component):
            raise SystemExit("Step plot needs --schedule, --instance, --bus and --component (or --from-csv FILE).")
        for label, path in (("schedule", args.schedule), ("instance", args.instance)):
            if not os.path.isfile(path):
                raise SystemExit("The %s file does not exist: %s" % (label, path))
        cfg = config.load(line, overrides=config.parse_overrides(args.overrides), tag=args.tag, make_dirs=False)
        print("step plot", flush=True)
        png, csv_path = plot.run(cfg, args.schedule, args.instance, args.bus, args.component,
                                 int(args.runs) if args.runs is not None else plot.RUNS, args.out, args.name, args.tag)
        print("done; figure %s, table %s" % (png, csv_path))
        return 0
    if args.step == "calibrate":
        if not args.lines:
            raise SystemExit("Step calibrate needs --lines L1,L2,...")
        cfg = config.load(line, overrides=config.parse_overrides(args.overrides), tag=args.tag, make_dirs=False)
        print("step calibrate", flush=True)
        from . import calibrate
        folder = calibrate.run(cfg, [x.strip() for x in args.lines.split(",") if x.strip()], args.quantile, args.name)
        print("done; outputs in %s" % folder)
        return 0
    if args.step == "validate":
        cfg = config.load(line, overrides=config.parse_overrides(args.overrides), tag=args.tag, make_dirs=False)
        print("step validate", flush=True)
        _, out_dir = run_validate(cfg, args)
        print("done; outputs in %s" % out_dir)
        return 0
    cfg = config.load(line, overrides=config.parse_overrides(args.overrides), tag=args.tag)
    if args.max_events is not None:
        cfg["max_events"] = args.max_events
    steps = ["blocks", "segments", "times", "sumo", "loads", "energy", "damage"] if args.step == "all" else [args.step]
    if cfg["overrides"] or cfg["tag"]:
        lines = ["tag: %s" % cfg["tag"]] if cfg["tag"] else []
        lines += ["%s = %r" % (k, v) for k, v in cfg["overrides"].items()]
        config.append_report(cfg, "Overrides of sim.yaml", lines)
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
        elif s == "sumo":
            from . import sumo_run
            sumo_run.run_step4(cfg)
        elif s == "loads":
            from . import loads
            loads.run(cfg)
        elif s == "energy":          # steps 5 and 6
            from . import energy
            energy.run(cfg)
        else:                        # step 7 and the comparison with the instance
            from . import damage
            damage.run(cfg, cfg["line"], os.path.dirname(cfg["line_dir"]))   # also writes check57.*
    print("done; outputs in %s" % cfg["line_dir"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
