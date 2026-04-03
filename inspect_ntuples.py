"""
inspect_ntuples.py

Explore the v2p1 ntuple directory and print branch names.
Run this first to confirm branch naming before running plot_jet_analysis.py.

Usage:
    unset PYTHONHOME
    python inspect_ntuples.py --indir /eos/.../v2p1
    python inspect_ntuples.py --file /path/to/file.root
"""

import ROOT
import os
import glob
import argparse

ROOT.gROOT.SetBatch(True)

TREE_NAME = "AnalysisMiniTree"
DEFAULT_INDIR = (
    "/eos/atlas/atlascerngroupdisk/phys-higp/PHOTON/hh-h-yy-couplings/v2p1/Run3_mc23"
)


def list_directory(indir):
    print(f"\n=== {indir} ===")
    try:
        entries = sorted(os.listdir(indir))
    except (PermissionError, FileNotFoundError) as e:
        print(f"  {e}")
        return
    dirs  = [e for e in entries if os.path.isdir(os.path.join(indir, e))]
    files = [e for e in entries if e.endswith(".root")]
    if dirs:
        print(f"Subdirectories ({len(dirs)}):")
        for d in dirs[:20]:
            print(f"  {d}/")
        if len(dirs) > 20:
            print(f"  ... and {len(dirs)-20} more")
    if files:
        print(f"\nROOT files ({len(files)}):")
        for f in files[:30]:
            print(f"  {f}")
        if len(files) > 30:
            print(f"  ... and {len(files)-30} more")


def inspect_file(filepath):
    print(f"\n=== Inspecting: {filepath} ===")
    f = ROOT.TFile.Open(filepath, "READ")
    if not f or f.IsZombie():
        print("  ERROR: cannot open file")
        return
    print("Objects in file:")
    for key in f.GetListOfKeys():
        print(f"  {key.GetName()}  ({key.GetClassName()})")

    tree = f.Get(TREE_NAME)
    if not tree:
        print(f"  {TREE_NAME} not found.")
        f.Close()
        return

    branches = sorted([b.GetName() for b in tree.GetListOfBranches()])
    jet_b = [b for b in branches if "jet" in b.lower()]

    print(f"\n{TREE_NAME} has {tree.GetEntries()} entries and {len(branches)} branches")
    print(f"\n  -- Jet-related branches ({len(jet_b)}) --")
    for b in jet_b:
        print(f"    {b}")
    print(f"\n  -- All branches --")
    for b in branches:
        print(f"    {b}")
    f.Close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indir", default=DEFAULT_INDIR)
    parser.add_argument("--file", default=None,
                        help="Inspect a specific ROOT file directly")
    args = parser.parse_args()

    if args.file:
        inspect_file(args.file)
        return

    list_directory(args.indir)

    all_root = sorted(glob.glob(os.path.join(args.indir, "**", "*.root"),
                                recursive=True))
    if not all_root:
        all_root = sorted(glob.glob(os.path.join(args.indir, "*.root")))

    print(f"\nTotal ROOT files: {len(all_root)}")
    if not all_root:
        print("No ROOT files found.")
        return

    # Search for key samples
    patterns = {
        "ggF HH SM (signal)": "*ggFHH_bbyy_SM*.root",
        "ttH background":     "*ttH_yy*.root",
    }
    print("\n=== Key sample search ===")
    first_found = None
    for name, pat in patterns.items():
        hits = sorted(glob.glob(os.path.join(args.indir, "**", pat), recursive=True))
        if not hits:
            hits = sorted(glob.glob(os.path.join(args.indir, pat)))
        status = f"{hits[0]}" if hits else "NOT FOUND"
        print(f"  {name:30s}: {status}")
        if hits and first_found is None:
            first_found = hits[0]

    sample = first_found or all_root[0]
    inspect_file(sample)


if __name__ == "__main__":
    main()
