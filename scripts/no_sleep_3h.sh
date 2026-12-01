#!/bin/bash
# Empêche la mise en veille du Mac, même capot fermé, pendant une durée limitée (3 h par défaut).
# Le réglage normal est rétabli automatiquement à la fin, même si on ferme le terminal.
#
# Usage   : sudo bash scripts/no_sleep_3h.sh [heures]
# Annuler : sudo bash scripts/no_sleep_3h.sh stop

set -euo pipefail

if [[ $EUID -ne 0 ]]; then
  echo "Ce script doit être lancé avec sudo : sudo bash $0 ${1:-}" >&2
  exit 1
fi

PIDFILE=/var/run/no_sleep_timer.pid

restore() {
  pmset -a disablesleep 0
  echo "Veille rétablie (disablesleep = 0)."
}

if [[ "${1:-}" == "stop" ]]; then
  [[ -f $PIDFILE ]] && kill "$(cat "$PIDFILE")" 2>/dev/null || true
  rm -f "$PIDFILE"
  restore
  exit 0
fi

HOURS=${1:-3}
SECONDS_TOTAL=$(( HOURS * 3600 ))

# Arrête un minuteur précédent s'il existe
[[ -f $PIDFILE ]] && kill "$(cat "$PIDFILE")" 2>/dev/null || true

pmset -a disablesleep 1
END=$(date -v+"${HOURS}"H "+%H:%M")
echo "Veille désactivée (même capot fermé) jusqu'à environ $END."

# Minuteur détaché : rétablit la veille après la durée choisie
nohup bash -c "sleep $SECONDS_TOTAL; pmset -a disablesleep 0; rm -f $PIDFILE" >/dev/null 2>&1 &
echo $! > "$PIDFILE"
echo "Pour annuler avant : sudo bash $0 stop"
