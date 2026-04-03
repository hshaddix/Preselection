"""
scan_cuts.py

Grid scan over (b-tagging WP, nCentralJets threshold, Vmax) to find the
combination that maximises S/sqrt(B) while the ABCD method remains valid.

For each point in the grid the script calls compute_abcd_yields() and
run_abcd() from plot_jet_analysis directly (no subprocess), so the ROOT
files are opened once per sample and the cut variation is done in-memory.

Usage
-----
# Quick test (1 file per sample):
  python scan_cuts.py --indir /eos/.../v2p1 --max-files 1

# Full scan with custom grid:
  python scan_cuts.py --indir /eos/.../v2p1 \\
      --WP 70 77 85 \\
      --nCentralJets 4 5 6 \\
      --Vmax 0.3 0.4 0.5 \\
      --Acut 0.5

# Custom signal / background samples:
  python scan_cuts.py --indir /eos/.../v2p1 \\
      --signal "kl=1 (SM):*ggFHH_bbyy_SM*.root" \\
      --bkg    "ttH:*ttH_yy*.root" \\
      --bkg    "yybb:*yybb_AF3*.root"

Output
------
  scan_results.csv    — full results table (one row per grid point)
  scan_results.txt    — human-readable table sorted by S/sqrt(B)
"""

import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_jet_analysis import (
    DEFAULT_INDIR,
    find_files,
    compute_abcd_yields,
    parse_sample_spec,
)

DEFAULT_WPS            = [65, 70, 77, 85, 90]
DEFAULT_N_CENTRAL_JETS = [4, 5, 6, 7]
DEFAULT_VMAXES         = [0.3, 0.4, 0.5, 0.6]
DEFAULT_ACUT           = 0.5


def scan(signal_file_lists, bkg_file_lists,
         wps, n_central_jets_list, v_maxes, a_cut):
    """Run the full grid scan and return a list of result dicts.

    Each result dict contains:
      wp, n_central_jets_max, v_cut, a_cut,
      S, B_obs, S_over_sqrtB,
      B_pred, closure_ratio, non_closure
    """
    results = []

    total = len(wps) * len(n_central_jets_list) * len(v_maxes)
    done  = 0

    for wp in wps:
        for ncj in n_central_jets_list:
            for vmax in v_maxes:
                done += 1
                print(f"\n[{done}/{total}] WP={wp}  nCentralJets<{ncj}  V<{vmax}  A<{a_cut}")

                S_sr = 0.0
                B_sr = B_B = B_C = B_D = 0.0

                for label, files in signal_file_lists:
                    y = compute_abcd_yields(
                        files, label,
                        n_central_jets_max=ncj, wp=wp,
                        v_cut=vmax, a_cut=a_cut,
                    )
                    if y is not None:
                        S_sr += y["SR"]

                for label, files in bkg_file_lists:
                    y = compute_abcd_yields(
                        files, f"bkg_{label}",
                        n_central_jets_max=ncj, wp=wp,
                        v_cut=vmax, a_cut=a_cut,
                    )
                    if y is not None:
                        B_sr += y["SR"]
                        B_B  += y["B"]
                        B_C  += y["C"]
                        B_D  += y["D"]

                s_over_sqrtB   = S_sr / math.sqrt(B_sr) if B_sr > 0 else 0.0
                B_pred         = (B_B * B_C / B_D) if B_D > 0 else float("nan")
                closure_ratio  = (B_pred / B_sr) if B_sr > 0 else float("nan")
                non_closure    = abs(closure_ratio - 1.0) if math.isfinite(closure_ratio) else float("nan")

                row = dict(
                    wp=wp, n_central_jets_max=ncj, v_cut=vmax, a_cut=a_cut,
                    S=S_sr, B_obs=B_sr, S_over_sqrtB=s_over_sqrtB,
                    B_pred=B_pred, closure_ratio=closure_ratio, non_closure=non_closure,
                )
                results.append(row)

                print(f"  → S={S_sr:.4f}  B={B_sr:.4f}  S/√B={s_over_sqrtB:.4f}  "
                      f"closure={closure_ratio:.4f}  non-closure={non_closure:.4f}")

    return results


def write_csv(results, path):
    if not results:
        return
    fieldnames = list(results[0].keys())
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved CSV: {path}")


def write_table(results, path, max_non_closure=None):
    """Write a human-readable text table sorted by S/sqrt(B) descending.

    Rows where non_closure > max_non_closure (if set) are flagged with '!'.
    """
    if not results:
        print("No results to write.")
        return

    rows = sorted(results, key=lambda r: r["S_over_sqrtB"], reverse=True)

    col_w = {
        "rank":       4,
        "WP":         4,
        "nCJ<":       5,
        "V<":         6,
        "A<":         5,
        "S":          10,
        "B_obs":      10,
        "S/√B":       10,
        "closure":    9,
        "non-clos.":  10,
        "flag":       5,
    }

    header = (
        f"{'#':>{col_w['rank']}}  "
        f"{'WP':>{col_w['WP']}}  "
        f"{'nCJ<':>{col_w['nCJ<']}}  "
        f"{'V<':>{col_w['V<']}}  "
        f"{'A<':>{col_w['A<']}}  "
        f"{'S':>{col_w['S']}}  "
        f"{'B_obs':>{col_w['B_obs']}}  "
        f"{'S/√B':>{col_w['S/√B']}}  "
        f"{'closure':>{col_w['closure']}}  "
        f"{'non-clos.':>{col_w['non-clos.']}}  "
        f"{'flag':<{col_w['flag']}}"
    )
    sep = "-" * len(header)

    lines = [sep, header, sep]
    for rank, row in enumerate(rows, 1):
        nc = row["non_closure"]
        flag = "!" if (max_non_closure is not None and math.isfinite(nc)
                       and nc > max_non_closure) else ""
        lines.append(
            f"{rank:>{col_w['rank']}}  "
            f"{row['wp']:>{col_w['WP']}}  "
            f"{row['n_central_jets_max']:>{col_w['nCJ<']}}  "
            f"{row['v_cut']:>{col_w['V<']}.2f}  "
            f"{row['a_cut']:>{col_w['A<']}.2f}  "
            f"{row['S']:>{col_w['S']}.4f}  "
            f"{row['B_obs']:>{col_w['B_obs']}.4f}  "
            f"{row['S_over_sqrtB']:>{col_w['S/√B']}.4f}  "
            f"{row['closure_ratio']:>{col_w['closure']}.4f}  "
            f"{nc:>{col_w['non-clos.']}.4f}  "
            f"{flag:<{col_w['flag']}}"
        )
    lines.append(sep)
    if max_non_closure is not None:
        lines.append(f"  '!' marks non-closure > {max_non_closure:.2f}")

    table = "\n".join(lines)
    print("\n" + table)
    with open(path, "w") as fh:
        fh.write(table + "\n")
    print(f"Saved table: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Grid scan over (WP, nCentralJets, Vmax) to maximise S/√B",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# Quick test with 1 file per sample:
  python scan_cuts.py --indir /eos/.../v2p1 --max-files 1

# Restrict to a subset of WPs and nCentralJets values:
  python scan_cuts.py --indir /eos/.../v2p1 --WP 70 77 --nCentralJets 5 6

# Custom samples:
  python scan_cuts.py --indir /eos/.../v2p1 \\
      --signal "kl=1:*ggFHH_bbyy_SM*.root" \\
      --bkg    "ttH:*ttH_yy*.root"

# Flag rows where non-closure exceeds 20%:
  python scan_cuts.py --indir /eos/.../v2p1 --max-non-closure 0.20
""",
    )
    parser.add_argument("--indir", default=DEFAULT_INDIR)
    parser.add_argument("--outdir", default="scan_output")
    parser.add_argument(
        "--signal", dest="signals", metavar="LABEL:PATTERN",
        action="append", default=[],
        help="Signal sample as 'label:glob_pattern'. Default: SM HH.",
    )
    parser.add_argument(
        "--bkg", dest="bkgs", metavar="LABEL:PATTERN",
        action="append", default=[],
        help="Background sample as 'label:glob_pattern'. Default: ttH.",
    )
    parser.add_argument(
        "--max-files", dest="max_files", type=int, default=0, metavar="N",
        help="Limit each sample to N files (0 = no limit).",
    )
    parser.add_argument(
        "--WP", dest="wps", type=int, nargs="+", default=DEFAULT_WPS,
        metavar="WP",
        choices=[65, 70, 77, 85, 90],
        help=f"b-tagging WPs to scan (default: {DEFAULT_WPS}).",
    )
    parser.add_argument(
        "--nCentralJets", dest="n_central_jets_list", type=int, nargs="+",
        default=DEFAULT_N_CENTRAL_JETS,
        metavar="N",
        help=(
            "nCentralJets upper bounds to scan (exclusive).  "
            f"Default: {DEFAULT_N_CENTRAL_JETS}."
        ),
    )
    parser.add_argument(
        "--Vmax", dest="v_maxes", type=float, nargs="+",
        default=DEFAULT_VMAXES,
        metavar="V",
        help=f"V upper bounds to scan (default: {DEFAULT_VMAXES}).",
    )
    parser.add_argument(
        "--Acut", dest="a_cut", type=float, default=DEFAULT_ACUT,
        metavar="A",
        help=f"Fixed A boundary for the ABCD regions (default: {DEFAULT_ACUT}).",
    )
    parser.add_argument(
        "--max-non-closure", dest="max_non_closure", type=float, default=0.20,
        metavar="F",
        help=(
            "Flag grid points in the output table where ABCD non-closure "
            "exceeds this fraction (default: 0.20 = 20%%)."
        ),
    )
    args = parser.parse_args()

    if not args.signals:
        args.signals = ["kl=1 (SM):*ggFHH_bbyy_SM*.root"]
    if not args.bkgs:
        args.bkgs = ["ttH:*ttH_yy*.root"]

    signal_file_lists = []
    for spec in args.signals:
        try:
            label, pattern = parse_sample_spec(spec, "--signal")
        except Exception as e:
            print(f"ERROR: {e}")
            return 1
        files = find_files(args.indir, pattern, max_files=args.max_files)
        print(f"Signal '{label}' ({pattern}): {len(files)} file(s)")
        signal_file_lists.append((label, files))

    bkg_file_lists = []
    for spec in args.bkgs:
        try:
            label, pattern = parse_sample_spec(spec, "--bkg")
        except Exception as e:
            print(f"ERROR: {e}")
            return 1
        files = find_files(args.indir, pattern, max_files=args.max_files)
        print(f"Background '{label}' ({pattern}): {len(files)} file(s)")
        bkg_file_lists.append((label, files))

    all_files = [f for _, fl in signal_file_lists + bkg_file_lists for f in fl]
    if not all_files:
        print("\nERROR: No files found.  Check --indir and sample patterns.")
        return 1

    os.makedirs(args.outdir, exist_ok=True)

    print(f"\nGrid size: {len(args.wps)} WPs × "
          f"{len(args.n_central_jets_list)} nCJ thresholds × "
          f"{len(args.v_maxes)} Vmax values = "
          f"{len(args.wps) * len(args.n_central_jets_list) * len(args.v_maxes)} points")

    results = scan(
        signal_file_lists, bkg_file_lists,
        wps=args.wps,
        n_central_jets_list=args.n_central_jets_list,
        v_maxes=args.v_maxes,
        a_cut=args.a_cut,
    )

    write_csv(results, os.path.join(args.outdir, "scan_results.csv"))
    write_table(results, os.path.join(args.outdir, "scan_results.txt"),
                max_non_closure=args.max_non_closure)

    # Print the single best valid point (non-closure <= max_non_closure)
    valid = [r for r in results
             if math.isfinite(r["non_closure"]) and r["non_closure"] <= args.max_non_closure]
    if valid:
        best = max(valid, key=lambda r: r["S_over_sqrtB"])
        print(f"\nBest valid point (non-closure ≤ {args.max_non_closure:.0%}):")
        print(f"  WP={best['wp']}  nCentralJets<{best['n_central_jets_max']}"
              f"  V<{best['v_cut']:.2f}  A<{best['a_cut']:.2f}")
        print(f"  S/√B={best['S_over_sqrtB']:.4f}  "
              f"closure={best['closure_ratio']:.4f}  "
              f"non-closure={best['non_closure']:.4f}")
    else:
        print("\nNo grid point passed the non-closure requirement.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
