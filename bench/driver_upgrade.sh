#!/usr/bin/env bash
# Upgrade the NVIDIA driver on a remote GPU host to the newest branch apt offers.
#
#   export SYS_STRESS_HOST=user@host
#   ./driver_upgrade.sh                 # show the plan (dry run, no changes)
#   ./driver_upgrade.sh --apply         # install the newest branch
#   ./driver_upgrade.sh --branch 620 --apply
#
# Why this exists: an unattended kernel update can leave the GPU driver dead
# (the DKMS package is removed or never rebuilt for the new kernel) and the
# installed branch is often several releases behind what the archive offers.
# This script picks the newest `nvidia-driver-<branch>-open` metapackage,
# prefers the prebuilt `linux-modules-nvidia-<branch>-open-<kernel>` package
# when the archive has one (seconds instead of a ~15 min DKMS build), and
# verifies the result with nvidia-smi.
#
# A loaded kernel module cannot be replaced in place while anything holds it
# (a display manager keeps nvidia_drm busy), so the script reports whether a
# reboot is required instead of pretending the upgrade is live.
set -euo pipefail

: "${SYS_STRESS_HOST:?Set SYS_STRESS_HOST to the ssh target (user@host). It is intentionally not stored in the repo.}"

APPLY=0
BRANCH=""
while [ $# -gt 0 ]; do
    case "$1" in
        --apply)  APPLY=1 ;;
        --branch) BRANCH="${2:?--branch needs a number, e.g. 620}"; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

ssh "$SYS_STRESS_HOST" bash -s -- "$APPLY" "${BRANCH:--}" <<'REMOTE'
set -euo pipefail
APPLY="$1"
WANT="$2"
[ "$WANT" = "-" ] && WANT=""
KREL="$(uname -r)"

say() { printf '%s\n' "$*"; }

current="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | awk 'NR==1' || true)"
say "kernel            : $KREL"
say "driver (live)     : ${current:-<none — nvidia-smi cannot talk to the driver>}"

# Newest branch the archive offers.  Transitional metapackages (e.g. 610, 615)
# depend on the real one, so the highest number is always the newest driver.
if [ -z "$WANT" ]; then
    WANT="$(apt-cache search --names-only '^nvidia-driver-[0-9]+-open$' 2>/dev/null \
            | sed -E 's/^nvidia-driver-([0-9]+)-open .*/\1/' | sort -V | tail -1)"
fi
[ -n "$WANT" ] || { say "no nvidia-driver-<branch>-open package found in the archive"; exit 1; }

cand="$(apt-cache madison "nvidia-driver-${WANT}-open" 2>/dev/null | awk -F'|' 'NR==1 {gsub(/ /,"",$2); print $2}')"
say "newest branch     : ${WANT} (${cand:-not available})"
[ -n "$cand" ] || exit 1

# Prebuilt kernel module for the running kernel?  Saves the DKMS build.
prebuilt="$(apt-cache policy "linux-modules-nvidia-${WANT}-open-${KREL}" 2>/dev/null \
            | awk '/Candidate:/ {print $2}')"
if [ -n "${prebuilt:-}" ] && [ "$prebuilt" != "(none)" ]; then
    say "kernel module     : prebuilt package linux-modules-nvidia-${WANT}-open-${KREL} (${prebuilt})"
else
    say "kernel module     : no prebuilt package — DKMS builds it (~15 min on Grace)"
fi

say ""
say "== plan =="
apt-get install -s "nvidia-driver-${WANT}-open" 2>&1 \
    | grep -E '^(Inst|Remv)' | sed 's/^/  /' | awk 'NR<=40' 

if [ "$APPLY" != "1" ]; then
    say ""
    say "dry run — re-run with --apply to install"
    exit 0
fi

say ""
say "== installing =="
DEBIAN_FRONTEND=noninteractive apt-get install -y "nvidia-driver-${WANT}-open" 2>&1 | tail -5

# The module on disk is new; the one in memory is still the old one.
loaded="$(sed -n 's/.*Module for [^ ]* *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version 2>/dev/null | awk 'NR==1')"
say ""
say "module on disk    : $(find "/lib/modules/${KREL}" -name 'nvidia.ko*' 2>/dev/null | awk 'NR==1')"
say "module in memory  : ${loaded:-<not loaded>}"

if [ "${loaded:-}" = "$WANT" ] || [ "${loaded%%.*}" = "$WANT" ]; then
    say "driver is live — no reboot needed"
else
    say "reboot required to load the new module (a display manager holds nvidia_drm)"
    say "  ssh $USER@\$(hostname) 'systemctl reboot'"
fi
REMOTE
