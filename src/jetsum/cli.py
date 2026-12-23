"""Command-line tools."""
from __future__ import annotations

import argparse
import sys
from dataclasses import fields


def dmplan(argv: list[str] | None = None) -> int:
    """``jetsum-dmplan``: print a DM plan for an observing setup."""
    from .frb import FRB_BANDS, DMPlan, FRBConfig, frb_preset
    ap = argparse.ArgumentParser(prog='jetsum-dmplan', description="Plan the DM trials of a single-pulse search.")
    ap.add_argument('--band', choices=sorted(FRB_BANDS), help="start from the band of a telescope")
    ap.add_argument('--config', help="read settings from a YAML file")
    ap.add_argument('--save', metavar='YAML', help="write the settings to a YAML file")
    ap.add_argument('--list', action='store_true', help="also print every DM trial")
    text = {'n_chan': int, 'n_boxcar': int, 'method': str, 'quantise': str}
    for f in fields(FRBConfig):
        flag = '--' + f.name.replace('_', '-')
        if f.name == 'downsample':
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            ap.add_argument(flag, type=text.get(f.name, float), default=None)
    args = ap.parse_args(argv)
    given = {f.name: getattr(args, f.name) for f in fields(FRBConfig) if getattr(args, f.name) is not None}
    try:
        base = FRBConfig.from_yaml(args.config).to_dict() if args.config else {}
        # A new limit on the delay replaces the DM limit stored in the file
        if 'max_delay' in given and 'dm_max' not in given:
            base.pop('dm_max', None)
        cfg = frb_preset(args.band, **{**base, **given}) if args.band else FRBConfig(**{**base, **given})
    except (TypeError, ValueError) as err:
        ap.error(str(err))
    plan = DMPlan(cfg)
    print(plan.summary())
    if args.list:
        print("\n".join(f"{dm:.4f}" for dm in plan.dms))
    if args.save:
        cfg.to_yaml(args.save)
    return 0


def testvectors(argv: list[str] | None = None) -> int:
    """``jetsum-testvectors``: write a suite of test vectors, or check the GPU kernels against one."""
    from .testvectors import verify_suite, write_suite
    ap = argparse.ArgumentParser(prog='jetsum-testvectors', description="Write or verify test vectors.")
    ap.add_argument('action', choices=('write', 'verify'))
    ap.add_argument('path', nargs='?', default='testvectors')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.action == 'write':
        for f in write_suite(args.path, args.seed):
            print(f"{f}  {f.stat().st_size / 1024:.0f} KiB")
        return 0
    errors = verify_suite(args.path)
    if not errors:
        print(f"no test vectors in {args.path}", file=sys.stderr)
        return 2
    bad = 0
    for name, err in errors.items():
        ok = err < (0.25 if name.startswith('search') else 1e-5)
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name:<28} {err:.2e}")
    return int(bad > 0)


def bench(argv: list[str] | None = None) -> int:
    """``jetsum-bench``: time ESAM against brute force."""
    from .bench import CASES, format_results, run_case, save_results
    ap = argparse.ArgumentParser(prog='jetsum-bench', description="Time ESAM plans against brute force.")
    ap.add_argument('cases', nargs='*', help=f"any of {', '.join(CASES)} (default: all)")
    ap.add_argument('--flags', default='measure', choices=('estimate', 'measure', 'patient'))
    ap.add_argument('--dtype', default='float32')
    ap.add_argument('--json', help="write results to this file")
    args = ap.parse_args(argv)
    unknown = set(args.cases) - set(CASES)
    if unknown:
        ap.error(f"unknown case(s) {sorted(unknown)}")
    results = [run_case(c, args.flags, args.dtype) for c in (args.cases or CASES)]
    print(format_results(results))
    if args.json:
        save_results(results, args.json)
    return 0
