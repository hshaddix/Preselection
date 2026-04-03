"""
plot_jet_analysis.py

Plots leading/subleading jet pT and jet multiplicity for signal (ggF HH)
and background samples, before and after the standard HHbbyy preselection.

Also supports 2D V vs A plots (--SMandBSM) comparing SM HH, BSM HH (kl=5,10),
yy+bb, and ttH with only photon-related preselection cuts applied.

  A = |E(bb) - E(yy)| / (E(bb) + E(yy))   [energy asymmetry]
  V = pT(yybb) / M(yybb)                    [vectorial pT fraction]

Requires ROOT (PyROOT) in the standard ATLAS environment.

Usage:
    python plot_jet_analysis.py --indir /eos/.../v2p1 --outdir plots/
    python plot_jet_analysis.py --indir /eos/.../v2p1 --nopTcut   # show jets below 25 GeV
    python plot_jet_analysis.py --indir /eos/.../v2p1 --bkg "diphoton:*yy_yy*.root"
    python plot_jet_analysis.py --indir /eos/.../v2p1 --normalize  # normalize to unit area
    python plot_jet_analysis.py --indir /eos/.../v2p1 --logy       # log scale y-axis
    python plot_jet_analysis.py --indir /eos/.../v2p1 --SMandBSM   # 2D V vs A plots
    python plot_jet_analysis.py --indir /eos/.../v2p1 --preSel minimum  # photon+nJets presel
    python plot_jet_analysis.py --indir /eos/.../v2p1 --preSel extra    # full presel + V cut
"""

import ROOT
import sys
import os
import glob
import argparse
import array

ROOT.gROOT.SetBatch(True)

DEFAULT_INDIR = (
    "/eos/atlas/atlascerngroupdisk/phys-higp/PHOTON/hh-h-yy-couplings/v2p1/Run3_mc23"
)
DEFAULT_OUTDIR = "plots"
TREE_NAME = "AnalysisMiniTree"

# Full HHbbyy preselection (RDataFrame / C++ RVec expressions)
# Use build_preselection() / build_preselection_no_btag() to parameterise
# the nCentralJets threshold.  The module-level constants use the default (< 6).

def build_preselection(n_central_jets_max=6):
    """Full HHbbyy preselection with configurable nCentralJets upper bound."""
    return (
        "bbyy_PASS_TRIGGERSINGLE_OR_DIPHOTON_NOSYS == 1"
        " && ph_pt_NOSYS.size() >= 2"
        " && bbyy_PASS_TRIGGER_MATCHINGSINGLE_OR_DIPHOTON_NOSYS == 1"
        " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton1_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton2_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton1_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton2_NOSYS) >= 1"
        " && bbyy_myy_NOSYS > 105000 && bbyy_myy_NOSYS < 160000"
        " && bbyy_nLeptons_NOSYS == 0"
        " && bbyy_nJets_NOSYS >= 2"
        f" && bbyy_nCentralJets_NOSYS < {n_central_jets_max}"
        " && bbyy_nBJets_NOSYS >= 2"
        " && (bbyy_Photon1_pt_NOSYS / bbyy_myy_NOSYS) > 0.35"
        " && (bbyy_Photon2_pt_NOSYS / bbyy_myy_NOSYS) > 0.25"
    )

PRESELECTION = build_preselection()

# Trigger + photon baseline only; all other cuts applied in the "after" state.
PRESELECTION_PHOTON_ONLY = (
    "bbyy_PASS_TRIGGERSINGLE_OR_DIPHOTON_NOSYS == 1"
    " && ph_pt_NOSYS.size() >= 2"
    " && bbyy_PASS_TRIGGER_MATCHINGSINGLE_OR_DIPHOTON_NOSYS == 1"
    " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton1_NOSYS) >= 1"
    " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton2_NOSYS) >= 1"
    " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton1_NOSYS) >= 1"
    " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton2_NOSYS) >= 1"
    " && bbyy_myy_NOSYS > 105000 && bbyy_myy_NOSYS < 160000"
)

# Minimum selection: photon-only cuts plus the jet multiplicity requirement.
# Matches the "photon" mode preselection used by --SMandBSM.
PRESELECTION_MINIMUM = PRESELECTION_PHOTON_ONLY + " && bbyy_nJets_NOSYS >= 2"

# Upper bound on V = pT(yybb)/M(yybb) applied in the "extra" preselection to
# suppress ttH background, which tends to populate higher-V regions.
V_EXTRA_MAX = 0.4

# Jets below this threshold are not stored in bbyy_Jet1/2_pt_NOSYS or counted in bbyy_nJets_NOSYS
JET_PT_CUT_GEV = 25.0

# PCBT score: integer 1-6 per jet, tightest WP it passes
#   5=70%, 4=77%, 3=85%, 2=90%, 1=fails all
# Require pcbt >= bin value to select at a given WP
PCBT_WP_BINS = {65: 6, 70: 5, 77: 4, 85: 3, 90: 2}

def build_preselection_no_btag(n_central_jets_max=6):
    """Full preselection without the b-tag cut; nCentralJets threshold configurable."""
    return (
        "bbyy_PASS_TRIGGERSINGLE_OR_DIPHOTON_NOSYS == 1"
        " && ph_pt_NOSYS.size() >= 2"
        " && bbyy_PASS_TRIGGER_MATCHINGSINGLE_OR_DIPHOTON_NOSYS == 1"
        " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton1_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_NonIso_NOSYS && ph_isPhoton2_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton1_NOSYS) >= 1"
        " && Sum(ph_baselineSelection_Tight_FixedCutLoose_NOSYS && ph_isPhoton2_NOSYS) >= 1"
        " && bbyy_myy_NOSYS > 105000 && bbyy_myy_NOSYS < 160000"
        " && bbyy_nLeptons_NOSYS == 0"
        " && bbyy_nJets_NOSYS >= 2"
        f" && bbyy_nCentralJets_NOSYS < {n_central_jets_max}"
        " && (bbyy_Photon1_pt_NOSYS / bbyy_myy_NOSYS) > 0.35"
        " && (bbyy_Photon2_pt_NOSYS / bbyy_myy_NOSYS) > 0.25"
    )

PRESELECTION_NO_BTAG = build_preselection_no_btag()


def btag_wp_cut(wp):
    """Return an RDataFrame filter string requiring >= 2 jets passing PCBT WP.

    Uses bbyy_Jet1/2_pcbt_NOSYS integer scores (1-6); a jet passes when its
    score is >= the minimum bin for the chosen working point.
    """
    pcbt_bin = PCBT_WP_BINS[wp]
    return (
        f"((bbyy_Jet1_pcbt_NOSYS >= {pcbt_bin})"
        f" + (bbyy_Jet2_pcbt_NOSYS >= {pcbt_bin})) >= 2"
    )


def find_files(indir, pattern, max_files=0):
    """Recursively find ROOT files matching pattern.

    max_files: if > 0, return at most that many files.
    """
    files = sorted(glob.glob(os.path.join(indir, "**", pattern), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(indir, pattern)))
    if max_files > 0:
        files = files[:max_files]
    return files


def build_chain(file_list):
    chain = ROOT.TChain(TREE_NAME)
    for f in file_list:
        chain.Add(f)
    return chain


def chain_to_rdf(chain):
    return ROOT.RDataFrame(chain)


def check_branch(rdf, name):
    return name in [str(c) for c in rdf.GetColumnNames()]


def define_jet_pt(rdf, use_raw=False):
    """Add jet1_pt_gev / jet2_pt_gev columns (leading/subleading pT in GeV).

    use_raw=True: always read from jet_pt_NOSYS vector (includes jets < 25 GeV).
    use_raw=False: prefer scalar bbyy_Jet1/2_pt_NOSYS branches (post-25 GeV cut).
    """
    cols = [str(c) for c in rdf.GetColumnNames()]

    if not use_raw and "bbyy_Jet1_pt_NOSYS" in cols and "bbyy_Jet2_pt_NOSYS" in cols:
        rdf = rdf.Define("jet1_pt_gev", "bbyy_Jet1_pt_NOSYS / 1000.0")
        rdf = rdf.Define("jet2_pt_gev", "bbyy_Jet2_pt_NOSYS / 1000.0")
    elif "jet_pt_NOSYS" in cols:
        rdf = rdf.Define("jet1_pt_gev", "jet_pt_NOSYS[0] / 1000.0")
        rdf = rdf.Define("jet2_pt_gev", "jet_pt_NOSYS[1] / 1000.0")
    else:
        print("  WARNING: No jet pT branch found (tried bbyy_Jet1_pt_NOSYS, jet_pt_NOSYS)")
        rdf = rdf.Define("jet1_pt_gev", "(double)-1.0")
        rdf = rdf.Define("jet2_pt_gev", "(double)-1.0")

    return rdf


def fill_histograms(file_list, label, no_pt_cut=False, normalize=False, presel="full", wp=None,
                    n_central_jets_max=6, v_max=V_EXTRA_MAX):
    """Fill before/after histograms for jet1_pt, jet2_pt, and njets.

    presel selects which "after" selection is applied and determines the
    corresponding "before" baseline:

      "minimum"  before = photon-only presel
                 after  = photon-only presel + nJets >= 2
                          (mirrors the 'photon' mode of --SMandBSM)

      "full"     before = photon-only presel   (default, original behaviour)
                 after  = full HHbbyy preselection

      "extra"    before = full HHbbyy preselection
                 after  = full preselection + V_ratio < V_EXTRA_MAX
                          where V = pT(yybb)/M(yybb); suppresses ttH which
                          tends to populate higher-V regions

    no_pt_cut=True: only relevant in "minimum" and "full" modes — the "before"
    histograms use raw jet_pt_NOSYS (all jets including those below 25 GeV).
    Has no effect in "extra" mode (the "before" is already the full presel).

    normalize=False (default): histograms are filled with event weights from
    weight_total_NOSYS (if available) and are NOT scaled to unit area.
    normalize=True: histograms are filled without per-event weights and are
    scaled to unit area (original behaviour).

    wp: if given (70, 77, 85, or 90), the "after" selection uses
    PRESELECTION_NO_BTAG plus a PCBT-score-based >= 2 b-jets cut at that
    working point, instead of the ntuple-level bbyy_nBJets_NOSYS >= 2 cut.
    """
    if not file_list:
        print(f"  WARNING: No files found for {label}")
        return None

    chain = build_chain(file_list)
    n_total = chain.GetEntries()
    print(f"  {label}: {len(file_list)} file(s), {n_total} total entries")

    rdf_all = chain_to_rdf(chain)

    cols = [str(c) for c in rdf_all.GetColumnNames()]
    has_raw_jet_vec = "jet_pt_NOSYS" in cols

    if presel == "extra":
        before_str = build_preselection(n_central_jets_max)
    else:
        before_str = PRESELECTION_PHOTON_ONLY

    rdf_before = rdf_all.Filter(before_str)

    weight_col = None
    if not normalize:
        if "weight_total_NOSYS" in cols:
            weight_col = "weight_total_NOSYS"
        else:
            print(f"  WARNING ({label}): weight_total_NOSYS branch not found — "
                  "filling histograms without event weights")

    def histo1d(rdf, model, col):
        if weight_col:
            return rdf.Histo1D(model, col, weight_col)
        return rdf.Histo1D(model, col)

    if presel == "extra":
        # "Before" is full presel which already requires nJets >= 2; no raw-jet
        # fallback needed (no_pt_cut is a no-op here).
        rdf_before_2j = define_jet_pt(rdf_before, use_raw=False)
        njets_col = "bbyy_nCentralJets_NOSYS"
    elif no_pt_cut and has_raw_jet_vec:
        # Use raw jet vector — includes jets below the 25 GeV threshold
        rdf_before_2j = rdf_before.Filter("(int)jet_pt_NOSYS.size() >= 2")
        rdf_before_2j = define_jet_pt(rdf_before_2j, use_raw=True)
        rdf_before = rdf_before.Define("njets_raw", "(int)jet_pt_NOSYS.size()")
        njets_col = "njets_raw"
    else:
        if no_pt_cut and not has_raw_jet_vec:
            print(f"  WARNING ({label}): jet_pt_NOSYS branch not found — "
                  "--nopTcut has no effect; ntuples only store jets >= 25 GeV")
        # bbyy_nJets_NOSYS counts only jets above 25 GeV; use nCentralJets for
        # the multiplicity plot so before/after compare the same variable
        rdf_before_2j = rdf_before.Filter("bbyy_nJets_NOSYS >= 2")
        rdf_before_2j = define_jet_pt(rdf_before_2j, use_raw=False)
        njets_col = "bbyy_nCentralJets_NOSYS"

    h_jet1_before = histo1d(
        rdf_before_2j,
        ROOT.RDF.TH1DModel(f"h_jet1_{label}_before", ";Leading jet p_{{T}} [GeV];Events",
                           40, 0, 200),
        "jet1_pt_gev",
    )
    h_jet2_before = histo1d(
        rdf_before_2j,
        ROOT.RDF.TH1DModel(f"h_jet2_{label}_before", ";Subleading jet p_{{T}} [GeV];Events",
                           40, 0, 200),
        "jet2_pt_gev",
    )
    h_njets_before = histo1d(
        rdf_before,
        ROOT.RDF.TH1DModel(f"h_njets_{label}_before", ";Jet multiplicity;Events",
                           12, -0.5, 11.5),
        njets_col,
    )

    if presel == "minimum":
        rdf_after = rdf_all.Filter(PRESELECTION_MINIMUM)
    elif presel == "extra":
        base_presel = (build_preselection_no_btag(n_central_jets_max) if wp is not None
                       else build_preselection(n_central_jets_max))
        rdf_after_base = rdf_all.Filter(base_presel)
        if wp is not None:
            rdf_after_base = rdf_after_base.Filter(btag_wp_cut(wp))
            print(f"  [WP={wp}] applying PCBT btag cut for extra presel")
        rdf_after_base, av_ok = define_av_variables(rdf_after_base)
        if av_ok:
            rdf_after = rdf_after_base.Filter(
                f"V_ratio >= 0.0 && V_ratio < {v_max}"
            )
        else:
            print(f"  WARNING ({label}): V computation failed — "
                  "extra presel V cut not applied; falling back to full presel")
            rdf_after = rdf_after_base
    else:  # "full"
        if wp is not None:
            print(f"  [WP={wp}] using PCBT btag cut (PRESELECTION_NO_BTAG + WP)")
            rdf_after = rdf_all.Filter(
                build_preselection_no_btag(n_central_jets_max)
            ).Filter(btag_wp_cut(wp))
        else:
            rdf_after = rdf_all.Filter(build_preselection(n_central_jets_max))

    rdf_after = define_jet_pt(rdf_after)

    h_jet1_after = histo1d(
        rdf_after,
        ROOT.RDF.TH1DModel(f"h_jet1_{label}_after", ";Leading jet p_{{T}} [GeV];Events",
                           40, 0, 200),
        "jet1_pt_gev",
    )
    h_jet2_after = histo1d(
        rdf_after,
        ROOT.RDF.TH1DModel(f"h_jet2_{label}_after", ";Subleading jet p_{{T}} [GeV];Events",
                           40, 0, 200),
        "jet2_pt_gev",
    )
    h_njets_after = histo1d(
        rdf_after,
        ROOT.RDF.TH1DModel(f"h_njets_{label}_after", ";Central jet multiplicity;Events",
                           12, -0.5, 11.5),
        "bbyy_nCentralJets_NOSYS",
    )

    n_before = rdf_before.Count().GetValue()
    n_after  = rdf_after.Count().GetValue()
    if presel == "minimum":
        before_desc, after_desc = "photon-only presel", "minimum presel"
    elif presel == "extra":
        before_desc, after_desc = "full presel", f"extra presel (V < {v_max})"
    else:
        before_desc, after_desc = "photon-only presel", "full presel"
    print(f"  {label}: {n_before} pass {before_desc}, "
          f"{n_after} pass {after_desc} "
          f"({100.0*n_after/n_before if n_before else 0:.1f}% of {before_desc}, "
          f"{100.0*n_after/n_total if n_total else 0:.1f}% of total)")

    def clone(h, name):
        c = h.GetPtr().Clone(name)
        c.SetDirectory(0)
        return c

    return {
        "before": {
            "jet1_pt": clone(h_jet1_before, f"jet1_{label}_before"),
            "jet2_pt": clone(h_jet2_before, f"jet2_{label}_before"),
            "njets":   clone(h_njets_before, f"njets_{label}_before"),
        },
        "after": {
            "jet1_pt": clone(h_jet1_after, f"jet1_{label}_after"),
            "jet2_pt": clone(h_jet2_after, f"jet2_{label}_after"),
            "njets":   clone(h_njets_after, f"njets_{label}_after"),
        },
    }


SIGNAL_COLOR_CYCLE = [
    ROOT.kBlue + 1,
    ROOT.kGreen + 2,
    ROOT.kMagenta + 1,
    ROOT.kOrange + 1,
    ROOT.kCyan + 2,
    ROOT.kViolet + 2,
]
BKG_COLOR_CYCLE = [
    ROOT.kRed + 1,
    ROOT.kTeal - 5,
    ROOT.kPink + 7,
    ROOT.kAzure + 7,
]

# Each entry: (display label, file glob pattern, ROOT colour)
# SM HH uses fullsim (603559); kl=5 and kl=10 are fastsim-only.
SM_BSM_SAMPLES = [
    ("SM HH (k#lambda=1)",   "*ggFHH_bbyy_SM_603559*fullsim.root",  ROOT.kBlue + 1),
    ("BSM HH (k#lambda=5)",  "*ggFHH_bbyy_kl5_AF3*.root",           ROOT.kGreen + 2),
    ("BSM HH (k#lambda=10)", "*ggFHH_bbyy_kl10_AF3*.root",          ROOT.kOrange + 1),
    ("yy+bb",                "*yybb_AF3*.root",                      ROOT.kRed + 1),
    ("ttH",                  "*ttH_yy*.root",                        ROOT.kMagenta + 1),
]


def define_av_variables(rdf):
    """Add A and V columns to an RDataFrame.

    A = |E(bb) - E(yy)| / (E(bb) + E(yy))
    V = pT(yybb) / M(yybb)

    Uses scalar bbyy_Photon1/2 and bbyy_Jet1/2 4-vector branches.
    Jet mass is included when bbyy_Jet1/2_m_NOSYS branches are present;
    otherwise jets are treated as massless (good approximation when pT >> m).
    M(yybb) is taken from bbyy_myybb_NOSYS when available; otherwise computed
    from the summed 4-momenta.

    Returns (rdf_with_new_cols, True) on success, or (rdf, False) on failure.
    """
    cols = [str(c) for c in rdf.GetColumnNames()]

    required = [
        "bbyy_Photon1_pt_NOSYS", "bbyy_Photon1_eta_NOSYS", "bbyy_Photon1_phi_NOSYS",
        "bbyy_Photon2_pt_NOSYS", "bbyy_Photon2_eta_NOSYS", "bbyy_Photon2_phi_NOSYS",
        "bbyy_Jet1_pt_NOSYS",    "bbyy_Jet1_eta_NOSYS",    "bbyy_Jet1_phi_NOSYS",
        "bbyy_Jet2_pt_NOSYS",    "bbyy_Jet2_eta_NOSYS",    "bbyy_Jet2_phi_NOSYS",
    ]
    missing = [b for b in required if b not in cols]
    if missing:
        print(f"  WARNING: Cannot compute A,V — missing branches: {missing}")
        return rdf, False

    has_jet_mass  = ("bbyy_Jet1_m_NOSYS" in cols and "bbyy_Jet2_m_NOSYS" in cols)
    has_myybb     = "bbyy_myybb_NOSYS" in cols

    # E(yy): photons are massless → E = pT * cosh(η)
    rdf = rdf.Define(
        "av_E_yy",
        "bbyy_Photon1_pt_NOSYS * cosh(bbyy_Photon1_eta_NOSYS)"
        " + bbyy_Photon2_pt_NOSYS * cosh(bbyy_Photon2_eta_NOSYS)",
    )

    # E(bb): E = sqrt((pT·cosh η)² + m²)  [or massless approximation]
    if has_jet_mass:
        rdf = rdf.Define(
            "av_E_bb",
            "sqrt(pow(bbyy_Jet1_pt_NOSYS * cosh(bbyy_Jet1_eta_NOSYS), 2)"
            "   + pow(bbyy_Jet1_m_NOSYS, 2))"
            " + sqrt(pow(bbyy_Jet2_pt_NOSYS * cosh(bbyy_Jet2_eta_NOSYS), 2)"
            "      + pow(bbyy_Jet2_m_NOSYS, 2))",
        )
    else:
        rdf = rdf.Define(
            "av_E_bb",
            "bbyy_Jet1_pt_NOSYS * cosh(bbyy_Jet1_eta_NOSYS)"
            " + bbyy_Jet2_pt_NOSYS * cosh(bbyy_Jet2_eta_NOSYS)",
        )

    rdf = rdf.Define(
        "A_asymm",
        "(av_E_yy + av_E_bb) > 0"
        " ? abs(av_E_bb - av_E_yy) / (av_E_bb + av_E_yy)"
        " : -1.0",
    )

    rdf = rdf.Define(
        "av_px_yybb",
        "bbyy_Photon1_pt_NOSYS * cos(bbyy_Photon1_phi_NOSYS)"
        " + bbyy_Photon2_pt_NOSYS * cos(bbyy_Photon2_phi_NOSYS)"
        " + bbyy_Jet1_pt_NOSYS   * cos(bbyy_Jet1_phi_NOSYS)"
        " + bbyy_Jet2_pt_NOSYS   * cos(bbyy_Jet2_phi_NOSYS)",
    )
    rdf = rdf.Define(
        "av_py_yybb",
        "bbyy_Photon1_pt_NOSYS * sin(bbyy_Photon1_phi_NOSYS)"
        " + bbyy_Photon2_pt_NOSYS * sin(bbyy_Photon2_phi_NOSYS)"
        " + bbyy_Jet1_pt_NOSYS   * sin(bbyy_Jet1_phi_NOSYS)"
        " + bbyy_Jet2_pt_NOSYS   * sin(bbyy_Jet2_phi_NOSYS)",
    )
    rdf = rdf.Define(
        "av_pT_yybb",
        "sqrt(av_px_yybb * av_px_yybb + av_py_yybb * av_py_yybb)",
    )

    # M(yybb): use pre-computed branch if available; otherwise derive from 4-momenta
    if has_myybb:
        rdf = rdf.Define("av_M_yybb", "bbyy_myybb_NOSYS")
    else:
        rdf = rdf.Define(
            "av_pz_yybb",
            "bbyy_Photon1_pt_NOSYS * sinh(bbyy_Photon1_eta_NOSYS)"
            " + bbyy_Photon2_pt_NOSYS * sinh(bbyy_Photon2_eta_NOSYS)"
            " + bbyy_Jet1_pt_NOSYS   * sinh(bbyy_Jet1_eta_NOSYS)"
            " + bbyy_Jet2_pt_NOSYS   * sinh(bbyy_Jet2_eta_NOSYS)",
        )
        rdf = rdf.Define("av_E_yybb", "av_E_yy + av_E_bb")
        rdf = rdf.Define(
            "av_M2_yybb",
            "av_E_yybb * av_E_yybb"
            " - av_px_yybb * av_px_yybb"
            " - av_py_yybb * av_py_yybb"
            " - av_pz_yybb * av_pz_yybb",
        )
        rdf = rdf.Define(
            "av_M_yybb",
            "av_M2_yybb > 0 ? sqrt(av_M2_yybb) : 0.0",
        )

    rdf = rdf.Define(
        "V_ratio",
        "av_M_yybb > 0 ? av_pT_yybb / av_M_yybb : -1.0",
    )

    return rdf, True


def fill_2d_histograms(file_list, label, presel="photon", n_central_jets_max=6):
    """Fill a normalised 2D histogram of A (x) vs V (y).

    presel: "photon" applies PRESELECTION_PHOTON_ONLY + nJets>=2;
            "full"   applies the full PRESELECTION (which already includes nJets>=2).
    At least 2 jets are required so the bb 4-momentum can be formed.
    The returned TH2D is normalised to unit integral for shape comparison.
    Returns None when no files are provided or required branches are missing.
    """
    if not file_list:
        print(f"  WARNING: No files found for {label}")
        return None

    chain = build_chain(file_list)
    n_total = chain.GetEntries()
    print(f"  {label}: {len(file_list)} file(s), {n_total} total entries")

    rdf = chain_to_rdf(chain)

    if presel == "full":
        # Full preselection already requires nJets >= 2
        rdf_sel = rdf.Filter(build_preselection(n_central_jets_max))
        n_base = rdf.Filter(build_preselection(n_central_jets_max)).Count().GetValue()
        print(f"  {label}: full presel={n_base}")
    else:
        # Photon-only preselection + ≥2 jets needed to form the bb system
        rdf_sel = rdf.Filter(PRESELECTION_PHOTON_ONLY).Filter("bbyy_nJets_NOSYS >= 2")
        n_ph  = rdf.Filter(PRESELECTION_PHOTON_ONLY).Count().GetValue()
        n_2j  = rdf_sel.Count().GetValue()
        print(f"  {label}: photon presel={n_ph}, +nJets≥2={n_2j}")

    rdf_sel, ok = define_av_variables(rdf_sel)
    if not ok:
        return None

    rdf_valid = rdf_sel.Filter("A_asymm >= 0.0 && V_ratio > 0.0")

    n_val = rdf_valid.Count().GetValue()
    print(f"  {label}: valid A,V={n_val}")

    h2 = rdf_valid.Histo2D(
        ROOT.RDF.TH2DModel(
            f"h2_VA_{label}",
            (";A = |E(bb) #minus E(#gamma#gamma)| / (E(bb) + E(#gamma#gamma))"
             ";V = p_{T}(yybb) / M(yybb)"),
            50, 0.0, 1.0,   # x: A ∈ [0, 1]
            50, 0.0, 1.5,   # y: V ∈ [0, 1.5]
        ),
        "A_asymm", "V_ratio",
    )

    h_clone = h2.GetPtr().Clone(f"h2_VA_{label}_clone")
    h_clone.SetDirectory(0)
    if h_clone.Integral() > 0:
        h_clone.Scale(1.0 / h_clone.Integral())

    return h_clone


def make_sm_bsm_plots(samples, outdir, presel="photon"):
    """Create 2D V vs A plots for SM HH, BSM HH (kl=5,10), yy+bb, and ttH.

    samples: list of (label, colour, TH2D) — TH2D already normalised to unit integral.
    presel:  "photon" or "full" — used to label output filenames.

    Produces two output files:
      sm_bsm_VA_{presel}_individual.png  — one COLZ panel per sample
      sm_bsm_VA_{presel}_overlay.png     — all samples overlaid as density contours
    """
    os.makedirs(outdir, exist_ok=True)

    valid = [(lbl, col, h2) for lbl, col, h2 in samples if h2 is not None]
    if not valid:
        print("  WARNING: No valid samples for SM+BSM 2D plots.")
        return

    n = len(valid)

    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    c_ind = ROOT.TCanvas("c_sm_bsm_individual", "SM+BSM 2D V vs A",
                         620 * ncols, 520 * nrows)
    c_ind.Divide(ncols, nrows)

    h_draws = []   # keep every clone alive until after SaveAs
    for i, (lbl, _col, h2) in enumerate(valid):
        c_ind.cd(i + 1)
        ROOT.gPad.SetRightMargin(0.16)
        ROOT.gPad.SetLeftMargin(0.13)
        ROOT.gPad.SetBottomMargin(0.14)
        ROOT.gPad.SetTopMargin(0.10)
        h_draw = h2.Clone(f"h2_draw_{i}")
        h_draw.SetDirectory(0)
        h_draw.SetTitle(lbl)
        h_draw.GetXaxis().SetTitleSize(0.048)
        h_draw.GetYaxis().SetTitleSize(0.048)
        h_draw.GetXaxis().SetTitleOffset(1.1)
        h_draw.GetYaxis().SetTitleOffset(1.2)
        h_draw.Draw("COLZ")
        h_draws.append(h_draw)   # prevent garbage collection
        ROOT.gPad.Update()

    ind_fname = f"sm_bsm_VA_{presel}_individual.png"
    c_ind.SaveAs(os.path.join(outdir, ind_fname))
    print(f"  Saved: {outdir}/{ind_fname}")

    # Overlay: contour lines for all samples on one pad
    c_ov = ROOT.TCanvas("c_sm_bsm_overlay", "SM+BSM 2D V vs A overlay", 820, 700)
    ROOT.gPad.SetLeftMargin(0.13)
    ROOT.gPad.SetRightMargin(0.05)
    ROOT.gPad.SetBottomMargin(0.13)
    ROOT.gPad.SetTopMargin(0.07)

    # Contour levels at 10 %, 30 %, 68 % of each histogram's maximum
    CONTOUR_FRACS = [0.10, 0.30, 0.68]

    cont_hists = []   # keep references alive for drawing
    for i, (lbl, col, h2) in enumerate(valid):
        h_cont = h2.Clone(f"h2_cont_{i}")
        h_cont.SetDirectory(0)
            mx = h_cont.GetMaximum()
        if mx > 0:
            h_cont.Scale(1.0 / mx)
        levels = array.array("d", CONTOUR_FRACS)
        h_cont.SetContour(len(levels), levels)
        h_cont.SetLineColor(col)
        h_cont.SetLineWidth(2)
        cont_hists.append((lbl, col, h_cont))

    frame = cont_hists[0][2].Clone("h2_frame")
    frame.SetDirectory(0)
    frame.Reset()
    frame.SetTitle(
        ";A = |E(bb) #minus E(#gamma#gamma)| / (E(bb) + E(#gamma#gamma))"
        ";V = p_{T}(yybb) / M(yybb)"
    )
    frame.GetXaxis().SetTitleSize(0.048)
    frame.GetYaxis().SetTitleSize(0.048)
    frame.GetXaxis().SetTitleOffset(1.1)
    frame.GetYaxis().SetTitleOffset(1.2)
    frame.Draw("AXIS")

    for _lbl, _col, h_cont in cont_hists:
        h_cont.Draw("CONT0 SAME")

    leg_y1 = max(0.12, 0.88 - 0.055 * n)
    leg = ROOT.TLegend(0.55, leg_y1, 0.93, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.038)
    leg.SetHeader("contours: 10%, 30%, 68% of max", "C")
    for lbl, _col, h_cont in cont_hists:
        leg.AddEntry(h_cont, lbl, "l")
    leg.Draw()

    ROOT.gPad.Update()
    ov_fname = f"sm_bsm_VA_{presel}_overlay.png"
    c_ov.SaveAs(os.path.join(outdir, ov_fname))
    print(f"  Saved: {outdir}/{ov_fname}")


def run_sm_bsm(indir, outdir, max_files=0, presel="photon"):
    """Coordinate the SM+BSM 2D V vs A analysis and produce output plots.

    presel: "photon" — photon-only preselection + nJets>=2
            "full"   — full HHbbyy preselection (includes nJets>=2)
    """
    print("\n=== SM + BSM 2D V vs A plots ===")
    if presel == "full":
        print("Using full preselection")
    else:
        print("Using photon-only preselection (+ nJets >= 2 for bb system)")

    samples = []
    for lbl, pattern, col in SM_BSM_SAMPLES:
        files = find_files(indir, pattern, max_files=max_files)
        print(f"\nSample '{lbl}' ({pattern}): {len(files)} file(s)")
        for f in files:
            print(f"  {f}")
        if not files:
            print(f"  WARNING: no files found — skipping '{lbl}'")
            samples.append((lbl, col, None))
            continue
        safe = lbl.replace(" ", "_").replace("=", "eq").replace("#", "").replace("(", "").replace(")", "").replace("lambda", "kl")
        print(f"  Filling 2D histogram for '{lbl}'...")
        h2 = fill_2d_histograms(files, safe, presel=presel)
        samples.append((lbl, col, h2))

    make_sm_bsm_plots(samples, outdir, presel=presel)


def style_hist(h, color, line_style, norm=False):
    h.SetLineColor(color)
    h.SetLineWidth(2)
    h.SetLineStyle(line_style)
    h.SetFillStyle(0)
    if norm and h.Integral() > 0:
        h.Scale(1.0 / h.Integral())


def draw_pad(c, pad_n, entries, title, xlabel, draw_jet_pt_line=False, no_pt_cut=False,
             normalize=False, bin_width=None, logy=False, presel="full", v_max=V_EXTRA_MAX):
    """Draw before/after histogram pairs on a single pad.

    entries: list of (label, color, h_before, h_after)
    Dashed = before, solid = after; the exact meaning depends on presel:
      "minimum"  dashed = photon sel. only,  solid = minimum presel
      "full"     dashed = photon sel. only,  solid = full presel  (default)
      "extra"    dashed = full presel,        solid = extra presel (V cut)
    normalize=True: scale histograms to unit area and label y-axis "Normalised entries".
    normalize=False (default): use event-weighted counts, label y-axis "Weighted events / X GeV".
    bin_width: if provided (and normalize=False), divide histogram contents by this value
               so the y-axis represents events per GeV rather than events per bin.
    logy=True: use a logarithmic y-axis scale.
    """
    c.cd(pad_n)
    ROOT.gPad.SetLeftMargin(0.14)
    ROOT.gPad.SetBottomMargin(0.14)
    ROOT.gPad.SetLogy(1 if logy else 0)

    refs = []

    for _label, color, h_before, h_after in entries:
        style_hist(h_before, color, ROOT.kDashed, norm=normalize)
        style_hist(h_after,  color, ROOT.kSolid,  norm=normalize)
        if not normalize and bin_width is not None:
            h_before.Scale(1.0 / bin_width)
            h_after.Scale(1.0 / bin_width)

    ymax = 0.0
    for _label, color, h_before, h_after in entries:
        ymax = max(ymax, h_before.GetMaximum(), h_after.GetMaximum())
    ymax *= (10.0 if logy else 1.4)

    if normalize:
        ylabel = "Normalised entries"
    elif bin_width is not None:
        ylabel = f"Events / {bin_width:.0f} GeV"
    else:
        ylabel = "Events"

    ymin = 1e-4 if logy else 0

    first = True
    for _label, color, h_before, h_after in entries:
        h_after.SetTitle(title)
        h_after.GetXaxis().SetTitle(xlabel)
        h_after.GetYaxis().SetTitle(ylabel)
        h_after.GetXaxis().SetTitleSize(0.05)
        h_after.GetYaxis().SetTitleSize(0.05)
        h_after.SetMaximum(ymax)
        h_after.SetMinimum(ymin)
        h_after.Draw("HIST" if first else "HIST SAME")
        h_before.Draw("HIST SAME")
        first = False

    thr_line = None
    if draw_jet_pt_line:
        thr_line = ROOT.TLine(JET_PT_CUT_GEV, ymin, JET_PT_CUT_GEV, ymax * 0.92)
        thr_line.SetLineColor(ROOT.kBlack)
        thr_line.SetLineWidth(2)
        thr_line.SetLineStyle(ROOT.kDotted)
        thr_line.Draw()
        refs.append(thr_line)

    n_rows = 2 * len(entries) + (1 if draw_jet_pt_line else 0)
    leg_y1 = max(0.10, 0.88 - 0.055 * n_rows)
    leg = ROOT.TLegend(0.44, leg_y1, 0.93, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.038)

    if presel == "minimum":
        before_label = "photon sel. only"
        after_label  = "minimum presel"
    elif presel == "extra":
        before_label = "full presel"
        after_label  = f"extra presel (V < {v_max})"
    else:  # "full"
        before_label = "photon sel. only (all jets)" if no_pt_cut else "photon sel. only"
        after_label  = "full presel"
    for label, _color, h_before, h_after in entries:
        leg.AddEntry(h_before, f"{label} ({before_label})", "l")
        leg.AddEntry(h_after,  f"{label} ({after_label})", "l")

    if draw_jet_pt_line and thr_line:
        leg.AddEntry(thr_line, f"p_{{T}} cut ({JET_PT_CUT_GEV:.0f} GeV)", "l")

    leg.Draw()
    ROOT.gPad.Update()
    refs.append(leg)

    return refs


def make_plots(signal_list, bkg_list, outdir, no_pt_cut=False, normalize=False, logy=False,
               presel_mode="full", v_max=V_EXTRA_MAX):
    os.makedirs(outdir, exist_ok=True)

    jet_pt_bin_width = 200.0 / 40  # 40 bins over [0, 200] GeV → 5 GeV/bin
    variables = [
        ("jet1_pt", "Leading jet p_{T}",    "Leading jet p_{T} [GeV]",    True,  jet_pt_bin_width),
        ("jet2_pt", "Subleading jet p_{T}", "Subleading jet p_{T} [GeV]", True,  jet_pt_bin_width),
        ("njets",   "Central jet multiplicity", "Central jet multiplicity",  False, None),
    ]

    for var_key, var_title, xlabel, do_line, bw in variables:
        c = ROOT.TCanvas(f"c_{var_key}", var_title, 1400, 600)
        c.Divide(2, 1)
        refs = []

        if signal_list:
            sig_entries = [
                (label, color, hists["before"][var_key], hists["after"][var_key])
                for label, color, hists in signal_list
            ]
            refs += draw_pad(c, 1, sig_entries,
                             title="ggF HH signals", xlabel=xlabel,
                             draw_jet_pt_line=do_line, no_pt_cut=no_pt_cut,
                             normalize=normalize, bin_width=bw, logy=logy,
                             presel=presel_mode, v_max=v_max)

        if bkg_list:
            bkg_entries = [
                (label, color, hists["before"][var_key], hists["after"][var_key])
                for label, color, hists in bkg_list
            ]
            bkg_title = " + ".join(label for label, _, __ in bkg_list)
            refs += draw_pad(c, 2, bkg_entries,
                             title=bkg_title, xlabel=xlabel,
                             draw_jet_pt_line=do_line, no_pt_cut=no_pt_cut,
                             normalize=normalize, bin_width=bw, logy=logy,
                             presel=presel_mode, v_max=v_max)

        c.SaveAs(os.path.join(outdir, f"{var_key}.png"))
        print(f"  Saved: {outdir}/{var_key}.png")

    c_sum = ROOT.TCanvas("c_summary", "Jet analysis summary", 1800, 900)
    c_sum.Divide(3, 2)
    refs_sum = []

    if signal_list:
        for col, (var_key, var_title, xlabel, do_line, bw) in enumerate(variables):
            sig_entries = [
                (label, color, hists["before"][var_key], hists["after"][var_key])
                for label, color, hists in signal_list
            ]
            refs_sum += draw_pad(c_sum, col + 1, sig_entries,
                                 title=f"ggF HH - {var_title}", xlabel=xlabel,
                                 draw_jet_pt_line=do_line, no_pt_cut=no_pt_cut,
                                 normalize=normalize, bin_width=bw, logy=logy,
                                 presel=presel_mode, v_max=v_max)

    if bkg_list:
        bkg_title = " + ".join(label for label, _, __ in bkg_list)
        for col, (var_key, var_title, xlabel, do_line, bw) in enumerate(variables):
            bkg_entries = [
                (label, color, hists["before"][var_key], hists["after"][var_key])
                for label, color, hists in bkg_list
            ]
            refs_sum += draw_pad(c_sum, 3 + col + 1, bkg_entries,
                                 title=f"{bkg_title} - {var_title}", xlabel=xlabel,
                                 draw_jet_pt_line=do_line, no_pt_cut=no_pt_cut,
                                 normalize=normalize, bin_width=bw, logy=logy,
                                 presel=presel_mode, v_max=v_max)

    c_sum.SaveAs(os.path.join(outdir, "jet_analysis_summary.png"))
    print(f"  Saved: {outdir}/jet_analysis_summary.png")


def fill_sigfrac(file_list, label, n_central_jets_max=6):
    """Compute weighted b-tagging efficiency at each WP for a sample.

    Applies PRESELECTION_NO_BTAG as the base selection, then for each WP in
    [65, 70, 77, 85, 90] sums weight_total_NOSYS for events additionally
    passing nBjets >= 2 at that working point using the PCBT score branches.
    weight_total_NOSYS is assumed present in all samples.

    Returns a dict {wp: (w_base, w_after)} with summed weights,
    or None when no files are provided.
    """
    if not file_list:
        print(f"  WARNING: No files found for {label}")
        return None

    chain = build_chain(file_list)
    n_total = chain.GetEntries()
    print(f"  {label}: {len(file_list)} file(s), {n_total} total entries")

    rdf = chain_to_rdf(chain)
    rdf_base = rdf.Filter(build_preselection_no_btag(n_central_jets_max))
    w_base = rdf_base.Sum("weight_total_NOSYS").GetValue()
    print(f"  {label}: weighted yield passing base presel (no btag) = {w_base:.4f}")

    results = {}
    for wp in [65, 70, 77, 85, 90]:
        w_after = rdf_base.Filter(btag_wp_cut(wp)).Sum("weight_total_NOSYS").GetValue()
        eff = w_after / w_base if w_base > 0 else 0.0
        print(f"  {label}: WP={wp}%  w_after={w_after:.4f}  eff={eff:.4f}")
        results[wp] = (w_base, w_after)
    return results


def make_sigfrac_plots(samples, outdir):
    """Plot b-tagging efficiency/rejection vs WP for signal and background samples.

    samples: list of (label, color, results_dict)
        results_dict: {wp: (n_base, n_after)} as returned by fill_sigfrac.

    Produces two output files:
      sigfrac_efficiency.png  — raw efficiency (n_after/n_base) vs WP
      sigfrac_roc.png         — signal efficiency vs background rejection
                                (one point per WP, labelled)
    """
    os.makedirs(outdir, exist_ok=True)

    wps = [65, 70, 77, 85, 90]
    wp_labels = [str(w) + "%" for w in wps]

    valid = [(lbl, col, res) for lbl, col, res in samples if res is not None]
    if not valid:
        print("  WARNING: No valid samples for --SigFrac plots.")
        return

    c_eff = ROOT.TCanvas("c_sigfrac_eff", "b-tag efficiency vs WP", 800, 600)
    ROOT.gPad.SetLeftMargin(0.14)
    ROOT.gPad.SetRightMargin(0.05)
    ROOT.gPad.SetBottomMargin(0.14)
    ROOT.gPad.SetTopMargin(0.08)
    ROOT.gPad.SetGridy(1)

    n_wps = len(wps)
    graphs = []
    ymax = 0.0

    for lbl, col, res in valid:
        effs = [res[w][1] / res[w][0] if res[w][0] > 0 else 0.0 for w in wps]
        ymax = max(ymax, max(effs))
        xs = array.array("d", range(n_wps))
        ys = array.array("d", effs)
        g = ROOT.TGraph(n_wps, xs, ys)
        g.SetLineColor(col)
        g.SetMarkerColor(col)
        g.SetLineWidth(2)
        g.SetMarkerStyle(20)
        g.SetMarkerSize(1.2)
        graphs.append((lbl, g))

    frame_eff = ROOT.TH1F("frame_eff", "", n_wps, -0.5, n_wps - 0.5)
    frame_eff.SetMinimum(0.0)
    frame_eff.SetMaximum(min(1.0, ymax * 1.3) if ymax > 0 else 1.0)
    frame_eff.GetYaxis().SetTitle("Weighted efficiency (#Sigma w_{pass} / #Sigma w_{base})")
    frame_eff.GetYaxis().SetTitleSize(0.048)
    frame_eff.GetYaxis().SetTitleOffset(1.3)
    frame_eff.GetYaxis().SetLabelSize(0.04)
    frame_eff.GetXaxis().SetTitle("b-tagging WP")
    frame_eff.GetXaxis().SetTitleSize(0.048)
    frame_eff.GetXaxis().SetTitleOffset(1.1)
    frame_eff.GetXaxis().SetNdivisions(n_wps, False)
    for i, lbl in enumerate(wp_labels):
        frame_eff.GetXaxis().SetBinLabel(i + 1, lbl)
    frame_eff.GetXaxis().SetLabelSize(0.05)
    frame_eff.SetStats(0)
    frame_eff.Draw("AXIS")

    leg_eff = ROOT.TLegend(0.55, 0.15, 0.93, 0.15 + 0.065 * len(graphs))
    leg_eff.SetBorderSize(0)
    leg_eff.SetFillStyle(0)
    leg_eff.SetTextSize(0.038)
    for lbl, g in graphs:
        g.Draw("LP SAME")
        leg_eff.AddEntry(g, lbl, "lp")
    leg_eff.Draw()

    l = ROOT.TLatex()
    l.SetNDC()
    l.SetTextFont(72)
    l.SetTextSize(0.045)
    l.DrawLatex(0.16, 0.88, "ATLAS")
    l.SetTextFont(42)
    l.DrawLatex(0.28, 0.88, "Internal")
    l.SetTextSize(0.035)
    l.DrawLatex(0.16, 0.82, "n_{Bjets} #geq 2 efficiency (weighted by weight_total_NOSYS)")

    eff_fname = os.path.join(outdir, "sigfrac_efficiency.png")
    c_eff.SaveAs(eff_fname)
    print(f"  Saved: {eff_fname}")
    ROOT.SetOwnership(c_eff, False)
    c_eff.Close()

    # First sample is signal; rest are backgrounds
    if len(valid) < 2:
        print("  INFO: Need >= 2 samples for ROC plot; skipping sigfrac_roc.png")
        return

    sig_lbl, sig_col, sig_res = valid[0]
    bkg_samples = valid[1:]

    sig_effs = [sig_res[w][1] / sig_res[w][0] if sig_res[w][0] > 0 else 0.0
                for w in wps]

    c_roc = ROOT.TCanvas("c_sigfrac_roc", "ROC: signal eff vs bkg rejection", 800, 600)
    ROOT.gPad.SetLeftMargin(0.14)
    ROOT.gPad.SetRightMargin(0.05)
    ROOT.gPad.SetBottomMargin(0.14)
    ROOT.gPad.SetTopMargin(0.08)
    ROOT.gPad.SetGridx(1)
    ROOT.gPad.SetGridy(1)

    frame_roc = ROOT.TH1F("frame_roc", "", 100, 0.0, 1.0)
    frame_roc.SetMinimum(0.0)
    frame_roc.SetMaximum(1.0)
    frame_roc.GetXaxis().SetTitle(f"{sig_lbl} efficiency")
    frame_roc.GetXaxis().SetTitleSize(0.048)
    frame_roc.GetXaxis().SetTitleOffset(1.1)
    frame_roc.GetXaxis().SetLabelSize(0.04)
    frame_roc.GetYaxis().SetTitle("Background rejection (1 #minus efficiency)")
    frame_roc.GetYaxis().SetTitleSize(0.048)
    frame_roc.GetYaxis().SetTitleOffset(1.3)
    frame_roc.GetYaxis().SetLabelSize(0.04)
    frame_roc.SetStats(0)
    frame_roc.Draw("AXIS")

    leg_roc = ROOT.TLegend(0.55, 0.15, 0.93, 0.15 + 0.065 * (len(bkg_samples) + 1))
    leg_roc.SetBorderSize(0)
    leg_roc.SetFillStyle(0)
    leg_roc.SetTextSize(0.038)

    roc_graphs = []
    roc_labels_objs = []
    for bkg_lbl, bkg_col, bkg_res in bkg_samples:
        bkg_effs = [bkg_res[w][1] / bkg_res[w][0] if bkg_res[w][0] > 0 else 0.0
                    for w in wps]
        rejections = [1.0 - e for e in bkg_effs]
        xs = array.array("d", sig_effs)
        ys = array.array("d", rejections)
        g_roc = ROOT.TGraph(len(wps), xs, ys)
        g_roc.SetLineColor(bkg_col)
        g_roc.SetMarkerColor(bkg_col)
        g_roc.SetLineWidth(2)
        g_roc.SetMarkerStyle(20)
        g_roc.SetMarkerSize(1.2)
        g_roc.Draw("LP SAME")
        leg_roc.AddEntry(g_roc, f"{bkg_lbl} rejection vs {sig_lbl}", "lp")
        roc_graphs.append(g_roc)

        tl = ROOT.TLatex()
        tl.SetTextSize(0.03)
        tl.SetTextColor(bkg_col)
        for i, wp in enumerate(wps):
            tl.DrawLatex(sig_effs[i] + 0.01, rejections[i] + 0.01, f"{wp}%")
        roc_labels_objs.append(tl)

    leg_roc.Draw()

    l2 = ROOT.TLatex()
    l2.SetNDC()
    l2.SetTextFont(72)
    l2.SetTextSize(0.045)
    l2.DrawLatex(0.16, 0.88, "ATLAS")
    l2.SetTextFont(42)
    l2.DrawLatex(0.28, 0.88, "Internal")
    l2.SetTextSize(0.035)
    l2.DrawLatex(0.16, 0.82, "Weighted b-tag ROC, n_{Bjets} #geq 2")

    roc_fname = os.path.join(outdir, "sigfrac_roc.png")
    c_roc.SaveAs(roc_fname)
    print(f"  Saved: {roc_fname}")
    ROOT.SetOwnership(c_roc, False)
    c_roc.Close()


def compute_abcd_yields(file_list, label, n_central_jets_max=6, wp=None,
                        v_cut=0.4, a_cut=0.5):
    """Return weighted yields in the four ABCD regions for one sample.

    The ABCD plane is spanned by:
      A = |E(bb)-E(yy)| / (E(bb)+E(yy))   (x-axis, energy asymmetry)
      V = pT(yybb) / M(yybb)               (y-axis, vectorial pT fraction)

    Region definitions (SR = signal region expected at low-A, low-V):
      SR  (A): A <  a_cut  AND  V <  v_cut
      B:       A >= a_cut  AND  V <  v_cut
      C:       A <  a_cut  AND  V >= v_cut
      D:       A >= a_cut  AND  V >= v_cut

    Base preselection applied:
      - build_preselection_no_btag(n_central_jets_max)
      - PCBT WP cut when wp is not None, else ntuple nBJets >= 2

    Returns a dict with keys "SR","B","C","D" each holding the sum of
    weight_total_NOSYS, or None when files are missing / branches absent.
    """
    if not file_list:
        print(f"  WARNING: No files found for {label}")
        return None

    chain = build_chain(file_list)
    print(f"  {label}: {len(file_list)} file(s), {chain.GetEntries()} total entries")

    rdf = chain_to_rdf(chain)
    cols = [str(c) for c in rdf.GetColumnNames()]

    if "weight_total_NOSYS" not in cols:
        print(f"  WARNING ({label}): weight_total_NOSYS not found — cannot compute yields")
        return None

    base_str = build_preselection_no_btag(n_central_jets_max)
    rdf_base = rdf.Filter(base_str)
    if wp is not None:
        rdf_base = rdf_base.Filter(btag_wp_cut(wp))
    else:
        rdf_base = rdf_base.Filter("bbyy_nBJets_NOSYS >= 2")

    rdf_av, ok = define_av_variables(rdf_base)
    if not ok:
        print(f"  WARNING ({label}): A,V computation failed — skipping ABCD")
        return None

    rdf_valid = rdf_av.Filter("A_asymm >= 0.0 && V_ratio > 0.0")

    def wsum(rdf_filtered):
        return rdf_filtered.Sum("weight_total_NOSYS").GetValue()

    yields = {
        "SR": wsum(rdf_valid.Filter(f"A_asymm <  {a_cut} && V_ratio <  {v_cut}")),
        "B":  wsum(rdf_valid.Filter(f"A_asymm >= {a_cut} && V_ratio <  {v_cut}")),
        "C":  wsum(rdf_valid.Filter(f"A_asymm <  {a_cut} && V_ratio >= {v_cut}")),
        "D":  wsum(rdf_valid.Filter(f"A_asymm >= {a_cut} && V_ratio >= {v_cut}")),
    }
    total = sum(yields.values())
    print(f"  {label}: ABCD yields  SR={yields['SR']:.3f}  B={yields['B']:.3f}"
          f"  C={yields['C']:.3f}  D={yields['D']:.3f}  total={total:.3f}")
    return yields


def run_abcd(indir, outdir, signal_file_lists, bkg_file_lists,
             n_central_jets_max=6, wp=None, v_cut=0.4, a_cut=0.5):
    """Compute S/sqrt(B) and ABCD closure for the given cut configuration.

    Signal region: A < a_cut AND V < v_cut.
    Background is estimated two ways:
      - Observed:  sum of weighted background yields in SR
      - Predicted: N_B * N_C / N_D  (ABCD method; uses background only)

    ABCD closure non-closure = (predicted - observed) / observed.
    A closure ratio near 1 (non-closure near 0) means the method is valid.

    Parameters
    ----------
    signal_file_lists : list of (label, file_list)
    bkg_file_lists    : list of (label, file_list)
    wp                : int or None — PCBT WP (65/70/77/85/90), None uses ntuple nBJets

    Returns a dict with keys:
      S, B_obs, S_over_sqrtB, B_pred, closure_ratio, non_closure
    or None when yields cannot be computed.
    """
    print(f"\n=== ABCD analysis: WP={wp}, nCentralJets<{n_central_jets_max}, "
          f"V<{v_cut}, A<{a_cut} ===")

    S_sr = 0.0
    B_sr, B_B, B_C, B_D = 0.0, 0.0, 0.0, 0.0

    for label, files in signal_file_lists:
        y = compute_abcd_yields(files, label, n_central_jets_max=n_central_jets_max,
                                wp=wp, v_cut=v_cut, a_cut=a_cut)
        if y is not None:
            S_sr += y["SR"]

    for label, files in bkg_file_lists:
        y = compute_abcd_yields(files, f"bkg_{label}", n_central_jets_max=n_central_jets_max,
                                wp=wp, v_cut=v_cut, a_cut=a_cut)
        if y is not None:
            B_sr += y["SR"]
            B_B  += y["B"]
            B_C  += y["C"]
            B_D  += y["D"]

    s_over_sqrtB = S_sr / (B_sr ** 0.5) if B_sr > 0 else 0.0
    B_pred = (B_B * B_C / B_D) if B_D > 0 else float("nan")
    closure_ratio = (B_pred / B_sr) if B_sr > 0 else float("nan")
    non_closure   = abs(closure_ratio - 1.0) if B_sr > 0 else float("nan")

    print(f"  S(SR)={S_sr:.4f}  B_obs(SR)={B_sr:.4f}  S/sqrt(B)={s_over_sqrtB:.4f}")
    print(f"  B_pred(SR)={B_pred:.4f}  closure={closure_ratio:.4f}  "
          f"non-closure={non_closure:.4f}")

    results = dict(
        wp=wp, n_central_jets_max=n_central_jets_max, v_cut=v_cut, a_cut=a_cut,
        S=S_sr, B_obs=B_sr, S_over_sqrtB=s_over_sqrtB,
        B_pred=B_pred, closure_ratio=closure_ratio, non_closure=non_closure,
    )

    os.makedirs(outdir, exist_ok=True)
    wp_tag   = f"WP{wp}" if wp is not None else "WPntuple"
    out_name = f"abcd_{wp_tag}_ncj{n_central_jets_max}_V{v_cut:.2f}_A{a_cut:.2f}.txt"
    out_path = os.path.join(outdir, out_name)
    with open(out_path, "w") as fh:
        fh.write(f"WP={wp}  nCentralJets<{n_central_jets_max}  V<{v_cut}  A<{a_cut}\n")
        fh.write(f"S(SR)          = {S_sr:.6f}\n")
        fh.write(f"B_obs(SR)      = {B_sr:.6f}\n")
        fh.write(f"S/sqrt(B)      = {s_over_sqrtB:.6f}\n")
        fh.write(f"B_pred(SR)     = {B_pred:.6f}\n")
        fh.write(f"closure_ratio  = {closure_ratio:.6f}\n")
        fh.write(f"non_closure    = {non_closure:.6f}\n")
        fh.write(f"B_B={B_B:.6f}  B_C={B_C:.6f}  B_D={B_D:.6f}\n")
    print(f"  Saved: {out_path}")

    return results


def inspect_branches(filepath):
    f = ROOT.TFile.Open(filepath, "READ")
    if not f or f.IsZombie():
        print(f"Cannot open {filepath}")
        return
    tree = f.Get(TREE_NAME)
    if not tree:
        print(f"{TREE_NAME} not found. Keys: {[k.GetName() for k in f.GetListOfKeys()]}")
        f.Close()
        return
    print(f"\nBranches in {filepath}:{TREE_NAME} ({tree.GetEntries()} entries):\n")
    branches = sorted([b.GetName() for b in tree.GetListOfBranches()])
    jet_branches = [b for b in branches if "jet" in b.lower()]
    print("  --- Jet-related ---")
    for b in jet_branches:
        print(f"    {b}")
    print("\n  --- All ---")
    for b in branches:
        print(f"    {b}")
    f.Close()


def parse_sample_spec(spec, arg_name):
    """Parse a sample spec of the form 'label:glob_pattern'."""
    if ":" not in spec:
        raise argparse.ArgumentTypeError(
            f"{arg_name} value must be 'label:pattern', got: {spec!r}"
        )
    label, pattern = spec.split(":", 1)
    return label.strip(), pattern.strip()


def main():
    parser = argparse.ArgumentParser(
        description="Plot jet pT and multiplicity before/after HHbbyy preselection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
# SM signal + default ttH background:
  python plot_jet_analysis.py --indir /eos/.../v2p1

# Overlay several kappa_lambda values:
  python plot_jet_analysis.py --indir /eos/.../v2p1 \\
    --signal "kl=1 (SM):*ggFHH_bbyy_SM*.root" \\
    --signal "kl=0:*ggFHH_bbyy_kl0p0*.root"  \\
    --signal "kl=2:*ggFHH_bbyy_kl2p0*.root"  \\
    --signal "kl=10:*ggFHH_bbyy_kl10p0*.root"

# Use diphoton background instead of ttH:
  python plot_jet_analysis.py --indir /eos/.../v2p1 \\
    --bkg "diphoton:*yy_yy*.root"

# Overlay multiple backgrounds:
  python plot_jet_analysis.py --indir /eos/.../v2p1 \\
    --bkg "ttH:*ttH_yy*.root" \\
    --bkg "diphoton:*yy_yy*.root"

# Show jets below 25 GeV (to visualise the pT cut effect):
  python plot_jet_analysis.py --indir /eos/.../v2p1 --nopTcut

# Normalize histograms to unit area (original behaviour):
  python plot_jet_analysis.py --indir /eos/.../v2p1 --normalize

# Log scale y-axis (recommended for yy+jets / yy+bb with tiny yields):
  python plot_jet_analysis.py --indir /eos/.../v2p1 --logy \\
    --bkg "yy+jets:*yy_yy*.root" --bkg "yy+bb:*yy_bb*.root"
""",
    )
    parser.add_argument("--indir", default=DEFAULT_INDIR)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    parser.add_argument("--inspect", action="store_true",
                        help="Print branch names from first file and exit")
    parser.add_argument(
        "--signal", dest="signals", metavar="LABEL:PATTERN",
        action="append", default=[],
        help=(
            "Signal sample to include, as 'label:glob_pattern'.  "
            "Repeat to overlay multiple kl values.  "
            "Default: 'kl=1 (SM):*ggFHH_bbyy_SM*.root'"
        ),
    )
    parser.add_argument(
        "--bkg", dest="bkgs", metavar="LABEL:PATTERN",
        action="append", default=[],
        help=(
            "Background sample to include, as 'label:glob_pattern'.  "
            "Repeat to overlay multiple backgrounds.  "
            "Default: 'ttH:*ttH_yy*.root'"
        ),
    )
    parser.add_argument(
        "--max-files", dest="max_files", type=int, default=0, metavar="N",
        help=(
            "Limit each sample to at most N files (useful for quick tests on "
            "large datasets).  Default: 0 = no limit."
        ),
    )
    parser.add_argument(
        "--nopTcut", action="store_true",
        help=(
            "In the 'before' histograms, use the raw jet_pt_NOSYS vector "
            "instead of bbyy_nJets_NOSYS / bbyy_Jet1/2_pt_NOSYS, so jets "
            "below the 25 GeV threshold are visible. The 25 GeV line is "
            "still drawn."
        ),
    )
    parser.add_argument(
        "--normalize", action="store_true",
        help=(
            "Normalize histograms to unit area (original behaviour). "
            "By default, histograms are filled with event weights from "
            "weight_total_NOSYS and are not scaled to unit area."
        ),
    )
    parser.add_argument(
        "--logy", action="store_true",
        help=(
            "Use a logarithmic y-axis scale. Recommended when overlaying "
            "samples with very different yields (e.g. yy+jets or yy+bb "
            "alongside larger backgrounds), so that small contributions "
            "after preselection remain visible."
        ),
    )
    parser.add_argument(
        "--SMandBSM", nargs="?", const="photon", choices=["photon", "full"],
        metavar="{photon,full}",
        help=(
            "Produce 2D V vs A shape-comparison plots for SM HH (kl=1), "
            "BSM HH (kl=5 and kl=10), yy+bb, and ttH.  "
            "Argument selects the preselection: 'photon' (default) applies "
            "only the photon-related cuts plus nJets >= 2; 'full' applies "
            "the complete HHbbyy preselection.  "
            "A = |E(bb)-E(yy)|/(E(bb)+E(yy)), V = pT(yybb)/M(yybb).  "
            "Outputs: sm_bsm_VA_{photon|full}_individual.png and "
            "sm_bsm_VA_{photon|full}_overlay.png."
        ),
    )
    parser.add_argument(
        "--WP", dest="wp", type=int, default=None, choices=[65, 70, 77, 85, 90],
        metavar="{65,70,77,85,90}",
        help=(
            "b-tagging working point to apply when selecting n_Bjets >= 2.  "
            "Uses per-jet PCBT integer scores (bbyy_Jet1/2_pcbt_NOSYS) instead "
            "of the ntuple-level bbyy_nBJets_NOSYS cut.  "
            "Allowed values: 65, 70, 77, 85, 90 (percent efficiency).  "
            "When not set the ntuple-level cut inside PRESELECTION is used."
        ),
    )
    parser.add_argument(
        "--SigFrac", dest="sigfrac", action="store_true", default=False,
        help=(
            "Plot the weighted (weight_total_NOSYS) fraction of events passing "
            "n_Bjets >= 2 at each b-tagging WP (65, 70, 77, 85, 90%%) for each signal and "
            "background sample specified via --signal / --bkg.  "
            "Produces sigfrac_efficiency.png (efficiency vs WP for all samples) "
            "and sigfrac_roc.png (signal efficiency vs background rejection, "
            "one point per WP).  "
            "The first --signal entry is treated as signal in the ROC plot; "
            "all --bkg entries are treated as backgrounds."
        ),
    )
    parser.add_argument(
        "--preSel", default="full", choices=["minimum", "full", "extra"],
        metavar="{minimum,full,extra}",
        help=(
            "Preselection level applied to the leading pT and multiplicity plots.  "
            "'minimum' uses the photon-only cuts plus nJets >= 2 as the 'after' "
            "state (mirrors the 'photon' mode of --SMandBSM); "
            "'full' applies the complete HHbbyy preselection (default); "
            "'extra' applies the full preselection plus an upper cut "
            f"V < {V_EXTRA_MAX} on V = pT(yybb)/M(yybb) to suppress ttH "
            "background which tends to populate higher-V regions.  "
            "The 'before' state is always one step looser than the chosen level "
            "(photon-only for 'minimum'/'full'; full presel for 'extra')."
        ),
    )
    parser.add_argument(
        "--nCentralJets", dest="n_central_jets_max", type=int, default=6,
        metavar="N",
        help=(
            "Upper bound on bbyy_nCentralJets_NOSYS (exclusive) in the "
            "preselection (default: 6, i.e. nCentralJets < 6).  "
            "Vary this together with --WP and --Vmax to scan for the best "
            "S/sqrt(B) using scan_cuts.py."
        ),
    )
    parser.add_argument(
        "--Vmax", dest="v_max", type=float, default=V_EXTRA_MAX,
        metavar="V",
        help=(
            "Upper bound on V = pT(yybb)/M(yybb) used as the V-axis boundary "
            f"in ABCD regions and in --preSel extra mode (default: {V_EXTRA_MAX}).  "
            "Signal region: V < Vmax."
        ),
    )
    parser.add_argument(
        "--Acut", dest="a_cut", type=float, default=0.5,
        metavar="A",
        help=(
            "Boundary in A = |E(bb)-E(yy)|/(E(bb)+E(yy)) separating the "
            "signal region (A < Acut) from the ABCD sideband (default: 0.5)."
        ),
    )
    parser.add_argument(
        "--abcd", action="store_true",
        help=(
            "Compute ABCD region yields and S/sqrt(B) for the current "
            "configuration (--WP, --nCentralJets, --Vmax, --Acut).  "
            "Signal region: A < Acut AND V < Vmax.  "
            "Reports observed B, predicted B (=N_B*N_C/N_D), "
            "closure ratio, and non-closure fraction."
        ),
    )
    args = parser.parse_args()

    if args.SMandBSM:
        run_sm_bsm(args.indir, args.outdir, max_files=args.max_files, presel=args.SMandBSM)
        if not args.signals and not args.bkgs:
            print("\nDone.")
            return 0

    if not args.signals:
        args.signals = ["kl=1 (SM):*ggFHH_bbyy_SM*.root"]
    if not args.bkgs:
        args.bkgs = ["ttH:*ttH_yy*.root"]

    signal_specs = []
    for spec in args.signals:
        try:
            label, pattern = parse_sample_spec(spec, "--signal")
        except argparse.ArgumentTypeError as e:
            print(f"ERROR: {e}")
            return 1
        signal_specs.append((label, pattern))

    bkg_specs = []
    for spec in args.bkgs:
        try:
            label, pattern = parse_sample_spec(spec, "--bkg")
        except argparse.ArgumentTypeError as e:
            print(f"ERROR: {e}")
            return 1
        bkg_specs.append((label, pattern))

    all_files = []
    signal_file_lists = []
    for label, pattern in signal_specs:
        files = find_files(args.indir, pattern, max_files=args.max_files)
        print(f"Signal '{label}' ({pattern}): {len(files)} file(s)")
        for f in files:
            print(f"  {f}")
        signal_file_lists.append((label, files))
        all_files.extend(files)

    bkg_file_lists = []
    for label, pattern in bkg_specs:
        files = find_files(args.indir, pattern, max_files=args.max_files)
        print(f"Background '{label}' ({pattern}): {len(files)} file(s)")
        for f in files:
            print(f"  {f}")
        bkg_file_lists.append((label, files))
        all_files.extend(files)

    if not all_files:
        print("\nERROR: No files found.")
        print(f"  --indir = {args.indir}")
        print("\nTip: run with --inspect to list branches in any .root file:")
        print("  python plot_jet_analysis.py --inspect "
              "--signal 'test:*.root' --indir <dir>")
        return 1

    if args.inspect:
        inspect_branches(all_files[0])
        return 0

    if args.nopTcut:
        print("\nNote: --nopTcut active — 'before' histograms use raw jet_pt_NOSYS "
              "(jets below 25 GeV included)")

    if args.preSel == "minimum":
        print(f"\nNote: --preSel minimum — 'after' state uses photon-only presel + nJets >= 2")
    elif args.preSel == "extra":
        print(f"\nNote: --preSel extra — 'after' state uses full presel + V < {args.v_max} "
              "(V = pT(yybb)/M(yybb))")

    if args.normalize:
        print("\nNote: --normalize active — histograms scaled to unit area")
    else:
        print("\nNote: histograms filled with weight_total_NOSYS event weights "
              "(use --normalize for unit-area normalization)")

    if args.logy:
        print("Note: --logy active — logarithmic y-axis scale")

    if args.wp is not None:
        print(f"\nNote: --WP {args.wp} active — using PCBT-score btag cut "
              f"(PCBT bin >= {PCBT_WP_BINS[args.wp]}) instead of nBJets_NOSYS")

    if args.sigfrac:
        print("\n=== --SigFrac: computing raw b-tag efficiency for all samples ===")
        sigfrac_samples = []
        for i, (label, files) in enumerate(signal_file_lists):
            if not files:
                print(f"\nWARNING: No files for signal '{label}', skipping.")
                sigfrac_samples.append((label, SIGNAL_COLOR_CYCLE[i % len(SIGNAL_COLOR_CYCLE)], None))
                continue
            print(f"\nFilling sigfrac for signal '{label}'...")
            res = fill_sigfrac(files, label, n_central_jets_max=args.n_central_jets_max)
            sigfrac_samples.append((label, SIGNAL_COLOR_CYCLE[i % len(SIGNAL_COLOR_CYCLE)], res))
        for i, (label, files) in enumerate(bkg_file_lists):
            if not files:
                print(f"\nWARNING: No files for background '{label}', skipping.")
                sigfrac_samples.append((label, BKG_COLOR_CYCLE[i % len(BKG_COLOR_CYCLE)], None))
                continue
            print(f"\nFilling sigfrac for background '{label}'...")
            res = fill_sigfrac(files, label, n_central_jets_max=args.n_central_jets_max)
            sigfrac_samples.append((label, BKG_COLOR_CYCLE[i % len(BKG_COLOR_CYCLE)], res))
        os.makedirs(args.outdir, exist_ok=True)
        make_sigfrac_plots(sigfrac_samples, args.outdir)
        if not signal_file_lists and not bkg_file_lists:
            print("\nDone.")
            return 0

    signal_list = []
    for i, (label, files) in enumerate(signal_file_lists):
        if not files:
            print(f"\nWARNING: No files for signal '{label}', skipping.")
            continue
        safe_label = label.replace(" ", "_").replace("=", "eq").replace("(", "").replace(")", "")
        print(f"\nFilling histograms for signal '{label}'...")
        hists = fill_histograms(files, safe_label, no_pt_cut=args.nopTcut,
                                normalize=args.normalize, presel=args.preSel,
                                wp=args.wp, n_central_jets_max=args.n_central_jets_max,
                                v_max=args.v_max)
        if hists:
            color = SIGNAL_COLOR_CYCLE[i % len(SIGNAL_COLOR_CYCLE)]
            signal_list.append((label, color, hists))

    bkg_list = []
    for i, (label, files) in enumerate(bkg_file_lists):
        if not files:
            print(f"\nWARNING: No files for background '{label}', skipping.")
            continue
        safe_label = label.replace(" ", "_").replace("=", "eq").replace("(", "").replace(")", "")
        print(f"\nFilling histograms for background '{label}'...")
        hists = fill_histograms(files, f"bkg_{safe_label}", no_pt_cut=args.nopTcut,
                                normalize=args.normalize, presel=args.preSel,
                                wp=args.wp, n_central_jets_max=args.n_central_jets_max,
                                v_max=args.v_max)
        if hists:
            color = BKG_COLOR_CYCLE[i % len(BKG_COLOR_CYCLE)]
            bkg_list.append((label, color, hists))

    if args.sigfrac and not signal_list and not bkg_list:
        print("\nDone.")
        return 0

    if args.abcd:
        run_abcd(
            args.indir, args.outdir,
            signal_file_lists=signal_file_lists,
            bkg_file_lists=bkg_file_lists,
            n_central_jets_max=args.n_central_jets_max,
            wp=args.wp,
            v_cut=args.v_max,
            a_cut=args.a_cut,
        )

    print(f"\nWriting plots to {args.outdir}/")
    make_plots(signal_list, bkg_list, args.outdir, no_pt_cut=args.nopTcut,
               normalize=args.normalize, logy=args.logy, presel_mode=args.preSel,
               v_max=args.v_max)

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
