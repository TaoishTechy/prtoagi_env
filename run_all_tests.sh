#!/usr/bin/env bash
# run_all_tests.sh - ProtoAGI v4.1 full verification suite
#
# Runs: (1) v4.0 49 self-tests, (2) v4.1 T01-T25 + Tier-2 tests,
# (3) all 5 new module self-tests, (4) a quick knockdown benchmark smoke test.
#
# Exit code 0 if ALL pass, 1 otherwise.
set -u
cd "$(dirname "$0")"
export SDL_VIDEODRIVER="${SDL_VIDEODRIVER:-dummy}"

PASS=0
FAIL=0

echo "================================================================"
echo "ProtoAGI v4.1 — Full Verification Suite"
echo "================================================================"

echo ""
echo "[1/4] v4.0 49 self-tests (env.py --test)"
if python env.py --test 2>&1 | tail -1 | grep -q "49/49 self-tests passed"; then
    echo "  PASS: 49/49 v4.0 self-tests"
    PASS=$((PASS+1))
else
    echo "  FAIL: v4.0 self-tests"
    FAIL=$((FAIL+1))
fi

echo ""
echo "[2/4] v4.1 T01-T25 + Tier-2 falsification suite (tests/test_v41.py)"
if python tests/test_v41.py 2>&1 | tail -3 | grep -q "^OK"; then
    N=$(python tests/test_v41.py 2>&1 | grep "Ran " | awk '{print $2}')
    echo "  PASS: ${N}/32 v4.1 tests"
    PASS=$((PASS+1))
else
    echo "  FAIL: v4.1 tests"
    FAIL=$((FAIL+1))
fi

echo ""
echo "[3/4] New module self-tests (auditor, curriculum_gate, recovery_sm, manifold, reward)"
MOD_PASS=0; MOD_FAIL=0
for m in auditor curriculum_gate recovery_sm manifold reward; do
    if python "$m.py" 2>&1 | tail -1 | grep -q "PASS"; then
        MOD_PASS=$((MOD_PASS+1))
    else
        MOD_FAIL=$((MOD_FAIL+1))
        echo "  FAIL: $m"
    fi
done
echo "  PASS: ${MOD_PASS}/5 modules"
[ "$MOD_FAIL" -eq 0 ] && PASS=$((PASS+1)) || FAIL=$((FAIL+1))

echo ""
echo "[4/4] Knockdown benchmark smoke test (3 trials, centred)"
if python env.py --knockdown 3 2>&1 | grep -q "KNOCKDOWN centred"; then
    echo "  PASS: benchmark runs without crash"
    PASS=$((PASS+1))
else
    echo "  FAIL: benchmark crashed"
    FAIL=$((FAIL+1))
fi

echo ""
echo "================================================================"
echo "Summary: ${PASS}/4 suites passed, ${FAIL} failed"
echo "================================================================"
[ "$FAIL" -eq 0 ]
