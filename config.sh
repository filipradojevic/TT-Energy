# Site settings shared by the measurement drivers (drivers/*.sh).
# Every value can be overridden from the environment, e.g.  TT_METAL_HOME=/opt/tt-metal bash 2_measure_validation.sh n300
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}

TTM_SUB=$REPO/third_party/tt-metal                            # submodule, pinned to the commit closest to our builds
[ -d "$TTM_SUB/build_Release" ] && TTM_DEF=$TTM_SUB || TTM_DEF=$HOME/tt-metal
TTM=${TT_METAL_HOME:-$TTM_DEF}                                 # tt-metal checkout, built with build_metal.sh (build_Release)
TOOLS=${TT_EMBER_DIR:-$REPO/third_party/ember-tools-sweep}     # TT-Ember: auto.py, parser.py
VENV=${TT_EMBER_VENV:-$HOME/tt-ember-venv}                     # Python venv with TT-Ember's requirements (see README)
WORK=${WORK_DIR:-$REPO/data}                                   # measurement output: $WORK/<campaign>/<board>/...
PLANS=${PLANS_DIR:-$REPO/plans}                                # measurement plans: <campaign>_plan_<board>.csv

PY=$VENV/bin/python; ACT=$VENV/bin/activate
TEL=$TTM/build_Release/tools/umd/telemetry
EX=$TTM/build_Release/programming_examples
BASE=$WORK                                                     # name used inside the drivers
