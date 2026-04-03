"""
check_bjet_pt.py  --  find the minimum bbyy_Jet1_pt when b-jets are required.

Usage:
    unset PYTHONHOME
    python check_bjet_pt.py --file /path/to/file.root
    python check_bjet_pt.py --file /path/to/file.root --preSel
    python check_bjet_pt.py --file /path/to/file.root --WP 77

--preSel: instead of using bbyy_* derived variables, apply the upstream
pre-selection on the raw recojet_antikt4PFlow_* vector branches:
    pt >= 20 GeV, |eta| < 4.5, passesOR == 1, jvt == 1, fjvt == 1
then require >= 2 jets surviving those cuts, and report the minimum
leading (Jet1) and sub-leading (Jet2) pT across all passing events.

--WP: replace the nBJets_NOSYS b-tagging requirement with a PCBT-score
based cut at the chosen working point (65, 70, 77, 85, or 90%).
Requires bbyy_Jet1_pcbt_NOSYS and bbyy_Jet2_pcbt_NOSYS branches.
"""
import argparse
import ROOT

ROOT.gROOT.SetBatch(True)

# PCBT score integer bins per WP (same mapping as plot_jet_analysis.py)
PCBT_WP_BINS = {65: 6, 70: 5, 77: 4, 85: 3, 90: 2}

parser = argparse.ArgumentParser()
parser.add_argument("--file", required=True)
parser.add_argument("--preSel", action="store_true",
                    help="Apply pre-selection on raw jet branches instead of bbyy_* variables")
parser.add_argument("--WP", dest="wp", type=int, default=None,
                    choices=[65, 70, 77, 85, 90],
                    help="Replace nBJets cut with PCBT-score cut at this working point %%")
args = parser.parse_args()


def btag_wp_cut(wp):
    """Filter string requiring >= 2 jets passing PCBT WP bin threshold."""
    pcbt_bin = PCBT_WP_BINS[wp]
    return (
        f"((bbyy_Jet1_pcbt_NOSYS >= {pcbt_bin})"
        f" + (bbyy_Jet2_pcbt_NOSYS >= {pcbt_bin})) >= 2"
    )

rdf = ROOT.RDataFrame("AnalysisMiniTree", args.file)

if args.preSel:
    # Build a mask of jets passing all pre-selection cuts, then collect
    # their pTs and require >= 2 surviving jets per event.
    rdf_ps = (rdf
        .Define("presel_mask",
                "recojet_antikt4PFlow_pt_NOSYS  >= 20000.f"
                " && abs(recojet_antikt4PFlow_eta_NOSYS) < 4.5f"
                " && recojet_antikt4PFlow_passesOR_NOSYS  == 1"
                " && recojet_antikt4PFlow_jvt_selection_NOSYS  == 1"
                " && recojet_antikt4PFlow_fjvt_selection_NOSYS == 1")
        .Define("presel_pts",
                "recojet_antikt4PFlow_pt_NOSYS[presel_mask]")
        .Filter("presel_pts.size() >= 2")
        # sort descending so index 0 = leading, index 1 = sub-leading
        .Define("sorted_pts",
                "ROOT::VecOps::Reverse(ROOT::VecOps::Sort(presel_pts))")
        .Define("presel_Jet1_pt", "sorted_pts[0]")
        .Define("presel_Jet2_pt", "sorted_pts[1]")
    )

    n_ps   = rdf_ps.Count().GetValue()
    min1   = rdf_ps.Min("presel_Jet1_pt").GetValue()
    min2   = rdf_ps.Min("presel_Jet2_pt").GetValue()
    print(f"[preSel] >= 2 jets pass presel ({n_ps} events)  ->  "
          f"min Jet1 pT = {min1/1000:.1f} GeV,  min Jet2 pT = {min2/1000:.1f} GeV")
    import sys; sys.exit(0)

if args.wp is not None:
    wp_cut = btag_wp_cut(args.wp)
    print(f"[WP={args.wp}%] PCBT-score cut: {wp_cut}")

    # Both jets pass WP
    r_wp = rdf.Filter(wp_cut)
    n_wp   = r_wp.Count().GetValue()
    min1_wp = r_wp.Min("bbyy_Jet1_pt_NOSYS").GetValue()
    min2_wp = r_wp.Min("bbyy_Jet2_pt_NOSYS").GetValue()
    print(f"  >= 2 jets pass WP={args.wp}% ({n_wp} events)  ->  "
          f"min Jet1 pT = {min1_wp/1000:.1f} GeV,  min Jet2 pT = {min2_wp/1000:.1f} GeV")

    # WP + nJets>=2 (to ensure no sentinel Jet2)
    r_wp_2j = rdf.Filter("bbyy_nJets_NOSYS >= 2").Filter(wp_cut)
    n_wp_2j   = r_wp_2j.Count().GetValue()
    min1_wp_2j = r_wp_2j.Min("bbyy_Jet1_pt_NOSYS").GetValue()
    min2_wp_2j = r_wp_2j.Min("bbyy_Jet2_pt_NOSYS").GetValue()
    print(f"  nJets>=2 && WP={args.wp}% ({n_wp_2j} events)  ->  "
          f"min Jet1 pT = {min1_wp_2j/1000:.1f} GeV,  min Jet2 pT = {min2_wp_2j/1000:.1f} GeV")

    # No b-tag req baseline for comparison
    rdf_2j = rdf.Filter("bbyy_nJets_NOSYS >= 2")
    min1_no = rdf_2j.Min("bbyy_Jet1_pt_NOSYS").GetValue()
    min2_no = rdf_2j.Min("bbyy_Jet2_pt_NOSYS").GetValue()
    print(f"  no b-tag req, nJets>=2  ->  "
          f"min Jet1 pT = {min1_no/1000:.1f} GeV,  min Jet2 pT = {min2_no/1000:.1f} GeV")

    import sys; sys.exit(0)

# Exactly 1 b-jet: Jet2 should be sentinel if bbyy_Jet2 means second b-jet
r_eq1 = rdf.Filter("bbyy_nBJets_NOSYS == 1")
min1_eq1 = r_eq1.Min("bbyy_Jet1_pt_NOSYS").GetValue()
min2_eq1 = r_eq1.Min("bbyy_Jet2_pt_NOSYS").GetValue()
n_eq1    = r_eq1.Count().GetValue()
print(f"nBJets == 1 ({n_eq1} events)  ->  min Jet1 pT = {min1_eq1/1000:.1f} GeV,  min Jet2 pT = {min2_eq1/1000:.1f} GeV")

for n_bjets in (1, 2):
    r = rdf.Filter(f"bbyy_nBJets_NOSYS >= {n_bjets}")
    min1 = r.Min("bbyy_Jet1_pt_NOSYS").GetValue()
    min2 = r.Min("bbyy_Jet2_pt_NOSYS").GetValue()
    n    = r.Count().GetValue()
    print(f"nBJets >= {n_bjets} ({n} events)  ->  min Jet1 pT = {min1/1000:.1f} GeV,  min Jet2 pT = {min2/1000:.1f} GeV")

# No b-jet requirement — what is the floor of bbyy_Jet1/2_pt_NOSYS itself?
rdf_2j = rdf.Filter("bbyy_nJets_NOSYS >= 2")
min1_no_btag = rdf_2j.Min("bbyy_Jet1_pt_NOSYS").GetValue()
min2_no_btag = rdf_2j.Min("bbyy_Jet2_pt_NOSYS").GetValue()
print(f"no b-tag req  ->  min Jet1 pT = {min1_no_btag/1000:.1f} GeV,  min Jet2 pT = {min2_no_btag/1000:.1f} GeV")

# nBJets>=1 + nJets>=2 should eliminate all sentinel Jet2 values
r_bjet1_2j = rdf.Filter("bbyy_nBJets_NOSYS >= 1 && bbyy_nJets_NOSYS >= 2")
min1_b1j2 = r_bjet1_2j.Min("bbyy_Jet1_pt_NOSYS").GetValue()
min2_b1j2 = r_bjet1_2j.Min("bbyy_Jet2_pt_NOSYS").GetValue()
n_b1j2    = r_bjet1_2j.Count().GetValue()
print(f"nBJets>=1 && nJets>=2 ({n_b1j2} events)  ->  min Jet1 pT = {min1_b1j2/1000:.1f} GeV,  min Jet2 pT = {min2_b1j2/1000:.1f} GeV")

