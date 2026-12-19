#!/usr/bin/env bash
# Exercise ds41 update with fake Docker and Git commands on the Station.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export HOME=$tmp DS41_CONFIG=$tmp/no-config PATH=$tmp:$PATH ACTIONS=$tmp/actions
ln -s "$root" "$tmp/recipe link"
cat > "$tmp/docker" <<'STUB'
#!/usr/bin/env bash
case "$1" in
  ps) [ "$SERVICE" != unavailable ] || exit 1; printf '%s\n' "$SERVICE" ;;
  inspect) [ "$MOUNT" != unavailable ] || exit 1; printf '%s\n' /dev/shm "$MOUNT" ;;
  pull) echo image >> "$ACTIONS" ;;
  *) exit 2 ;;
esac
STUB
cat > "$tmp/git" <<'STUB'
#!/usr/bin/env bash
case "$3" in
  remote) exit 0 ;;
  pull) [ "$4" = --ff-only ] && echo recipe >> "$ACTIONS" ;;
  *) exit 2 ;;
esac
STUB
chmod +x "$tmp/docker" "$tmp/git"
check() {
  : > "$ACTIONS"
  result=blocked
  if SERVICE="$1" MOUNT="$2" bash "$root/ds41" update > "$tmp/log" 2>&1; then
    result=allowed
    [ "$(cat "$ACTIONS")" = $'recipe\nimage' ]
  else
    [ ! -s "$ACTIONS" ]
  fi
  if [ "$result" != "$3" ]; then cat "$tmp/log"; exit 1; fi
}
check ds41 "$root/fastpath" blocked
check ds41-sidecar "$tmp/recipe link/fastpath/peer3" blocked
check unavailable "" blocked
check ds41 unavailable blocked
check ds41 "$root-other/fastpath" allowed
check "" "" allowed
echo "PASS: update leaves both live mounts alone, including symlinks"
