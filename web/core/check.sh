#!/bin/sh
# Compares the C port of the emulator core (web/core) with the Pascal fxrun: runs key scripts on
# both, printing the display and all 128 registers after every "wait", and diffs the output.
#   web/core/check.sh [script.txt ...]       (default: every examples/*/run.txt and examples/*.txt)
#   ROMDIR=out/rom-bounce web/core/check.sh script.txt
# Needs build/fxrun (./build.sh) and a C compiler.
set -e
cd "$(dirname "$0")/../.."
T=${TMPDIR:-/tmp}/fxcheck.$$; mkdir -p "$T"; trap 'rm -rf "$T"' EXIT
cc -O2 -o "$T/fxcli" web/core/fx.c web/core/script.c web/core/fxcli.c
REGS=$(python3 -c 'print(" ".join("%02X" % i for i in range(128)))')
[ $# -gt 0 ] || set -- examples/*/run.txt examples/*.txt
fail=0
for s in "$@"; do
  grep -v -i -E '^\s*(shot|record|scale)\b' "$s" | awk -v r="$REGS" '{print} tolower($1)=="wait"{print "ascii"; print "regs " r}' > "$T/s.txt"
  echo "ascii" >> "$T/s.txt"; echo "regs $REGS" >> "$T/s.txt"
  ./build/fxrun -d "${ROMDIR:-rom}" "$T/s.txt" > "$T/p.out" 2>&1 || true
  "$T/fxcli" -d "${ROMDIR:-rom}" "$T/s.txt" > "$T/c.out" 2>&1 || true
  if cmp -s "$T/p.out" "$T/c.out"; then echo "same      $s ($(grep -c REGS "$T/c.out") checkpoints)"
  else echo "DIFFERENT $s"; diff "$T/p.out" "$T/c.out" | head -20; fail=1; fi
done
exit $fail
