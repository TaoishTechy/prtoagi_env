#!/usr/bin/env bash
# menu.sh — ProtoAGI v3.2 control menu
# Streamlines launching the sim, loading maps, running tests, analysis, and training examples.
# Usage: ./menu.sh   or   bash menu.sh

set -euo pipefail
cd "$(dirname "$0")"

VERSION="3.2"
BOLD=$(tput bold 2>/dev/null || echo "")
RESET=$(tput sgr0 2>/dev/null || echo "")

banner() {
  echo "============================================================"
  echo "${BOLD}PROTOAGI ${VERSION}${RESET} — Control Menu"
  echo "============================================================"
}

list_maps() {
  echo "Available maps:"
  python3 -c "
from map_loader import list_maps
maps = sorted(list_maps())
for i, m in enumerate(maps, 1):
    print(f'  {i:2d}. {m}')
print(f'\nTotal: {len(maps)}')
"
}

list_plugins() {
  echo "Training plugins (12 essential):"
  python3 -c "
from plugins import list_plugins
for p in list_plugins():
    print(f'  - {p}')
"
}

run_sim() {
  local map="${1:-}"
  echo "Launching interactive environment..."
  if [[ -n "$map" ]]; then
    echo "Requested map: $map (load via training manager after start, or edit config)"
  fi
  python3 env.py
}

run_tests() {
  echo "Running full self-test suite..."
  python3 env.py --test
}

run_analysis() {
  echo "Running science-grade analysis..."
  python3 analysis.py --auto || python3 analysis.py
}

run_example() {
  echo "Running training system example..."
  python3 example_training.py
}

load_map_interactive() {
  list_maps
  echo
  read -rp "Enter map id (or number): " choice
  if [[ "$choice" =~ ^[0-9]+$ ]]; then
    map_id=$(python3 -c "
from map_loader import list_maps
maps = sorted(list_maps())
idx = int('$choice') - 1
print(maps[idx] if 0 <= idx < len(maps) else '')
")
  else
    map_id="$choice"
  fi
  if [[ -z "$map_id" ]]; then
    echo "Invalid selection."
    return
  fi
  echo "Loading map: $map_id"
  python3 -c "
from training_manager import TrainingManager
tm = TrainingManager()
ok = tm.load_map('$map_id')
print('Loaded:' if ok else 'Failed:', tm.current_map_id or 'none')
print(tm.summary())
"
}

show_status() {
  echo "Current system status:"
  python3 -c "
from training_manager import TrainingManager
from map_loader import list_maps
from plugins import list_plugins
tm = TrainingManager()
print(f'  Plugins loaded : {len(list_plugins())}')
print(f'  Maps available : {len(list_maps())}')
print(f'  Default goals  : {tm.goals.summary()}')
print('  Entities       :', [e.display_name for e in tm.entities.list_all()] or '(none yet)')
"
}

while true; do
  banner
  echo " 1) Launch interactive sim (env.py)"
  echo " 2) List maps"
  echo " 3) Load a map (training manager)"
  echo " 4) List training plugins"
  echo " 5) Run self-tests"
  echo " 6) Run science-grade analysis"
  echo " 7) Run training example"
  echo " 8) Show system status"
  echo " 9) Headless benchmark (600 frames)"
  echo " 0) Exit"
  echo "------------------------------------------------------------"
  read -rp "Select: " opt
  case "$opt" in
    1) run_sim ;;
    2) list_maps ;;
    3) load_map_interactive ;;
    4) list_plugins ;;
    5) run_tests ;;
    6) run_analysis ;;
    7) run_example ;;
    8) show_status ;;
    9) python3 env.py --headless --frames 600 ;;
    0) echo "Bye."; exit 0 ;;
    *) echo "Unknown option." ;;
  esac
  echo
  read -rp "Press Enter to continue..." _
done
