#!/bin/bash
# run_plot_jet_analysis.sh
#
# Wrapper that clears conflicting PYTHONHOME before running the plotting script.
# Use this on lxplus / ATLAS environments where PYTHONHOME may be set by a
# previous 'lsetup' or ATLAS release source command.
#
# Usage:
#   bash run_plot_jet_analysis.sh [--indir DIR] [--outdir DIR] [any other args]
#
# Example:
#   bash run_plot_jet_analysis.sh \
#       --indir /eos/atlas/atlascerngroupdisk/phys-higp/PHOTON/hh-h-yy-couplings/v2p1/Run3_mc23 \
#       --outdir plots/

unset PYTHONHOME
unset PYTHONPATH

# Source ROOT if not already available
if ! python -c "import ROOT" 2>/dev/null; then
    echo "ROOT not found in current Python. Trying to source LCG..."
    if [ -f /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh ]; then
        source /cvmfs/sft.cern.ch/lcg/views/LCG_106/x86_64-el9-gcc13-opt/setup.sh
    elif [ -f /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh ]; then
        source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh
    else
        echo "ERROR: Could not find LCG setup script. Please source ROOT manually."
        exit 1
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python "${SCRIPT_DIR}/plot_jet_analysis.py" "$@"
