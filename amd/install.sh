#!/usr/bin/env bash
# AMD GPU (ROCm) driver + Docker install for the gpu-stress test.
#
# Resolves the newest ROCm / amdgpu-dkms release published on repo.radeon.com
# (override with ROCM_VERSION / AMDGPU_VERSION), installs the DKMS kernel
# driver + ROCm userspace, installs Docker (matching the NVIDIA install.sh
# flow), then builds the vendor-neutral gpu-stress image from the newest
# rocm/pytorch tag that matches the installed ROCm version.
#
# Covers Instinct MI350P/MI350X/MI355X (gfx950), MI300X/MI325X (gfx942),
# Radeon AI PRO R9700 (gfx1201) and every other ROCm-supported card.
#
# Run as root:
#
#   sudo bash install.sh
set -euo pipefail

. /etc/os-release
CODENAME="${VERSION_CODENAME:-noble}"
ARCH="$(dpkg --print-architecture)"

log() { printf '\n=== %s\n' "$*"; }

# Highest stable version directory (X.Y[.Z]) published under $1.
latest_version() {
    curl -fsSL "$1" \
        | grep -oE 'href="[0-9]+(\.[0-9]+)+/"' \
        | sed -E 's/href="([^"]+)\/"/\1/' \
        | grep -vE 'alpha|beta|rc' \
        | sort -V | tail -n 1
}

log "Installing prerequisites"
apt-get update -y
apt-get install -y ca-certificates curl gnupg wget "linux-headers-$(uname -r)" build-essential

ROCM_VERSION="${ROCM_VERSION:-$(latest_version https://repo.radeon.com/rocm/apt/)}"
AMDGPU_VERSION="${AMDGPU_VERSION:-$(latest_version https://repo.radeon.com/amdgpu/)}"
[ -n "${ROCM_VERSION}" ] || { echo "could not resolve the latest ROCm version" >&2; exit 1; }
[ -n "${AMDGPU_VERSION}" ] || { echo "could not resolve the latest amdgpu version" >&2; exit 1; }

log "Installing AMDGPU ${AMDGPU_VERSION} + ROCm ${ROCM_VERSION} for Ubuntu ${CODENAME} (${ARCH})"

# APT keyring directory recommended by the distribution maintainers.
mkdir -p /etc/apt/keyrings
curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key \
    | gpg --dearmor --yes -o /etc/apt/keyrings/rocm.gpg

# Kernel-mode (amdgpu) driver repo for the detected codename.
echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/amdgpu/${AMDGPU_VERSION}/ubuntu ${CODENAME} main" \
    > /etc/apt/sources.list.d/amdgpu.list
# ROCm userspace packages repo.
echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} ${CODENAME} main" \
    > /etc/apt/sources.list.d/rocm.list
printf 'Package: *\nPin: release o=repo.radeon.com\nPin-Priority: 600\n' \
    > /etc/apt/preferences.d/rocm-pin-600
apt-get update -y

# amdgpu-dkms brings the up-to-date kernel module and the matching firmware
# blobs required by recent ASICs (gfx950 / gfx942 / gfx1201) that the stock
# linux-firmware and the distro kernel do not know yet.  rocm-smi-lib and
# amd-smi-lib provide the rocm-smi / amd-smi CLIs used by the stress test
# monitor; rocm-bandwidth-test is the reference HBM / PCIe bandwidth probe.
apt-get install -y amdgpu-dkms rocm-core rocm-smi-lib amd-smi-lib rocm-bandwidth-test

# Put the SMI tools on PATH (the packages install into /opt/rocm/bin).
for tool in rocm-smi amd-smi; do
    if [ -x "/opt/rocm/bin/${tool}" ] && ! command -v "${tool}" >/dev/null 2>&1; then
        ln -sf "/opt/rocm/bin/${tool}" "/usr/local/bin/${tool}"
    fi
done

# Some AMD GPUs have no display pipeline, or the amdgpu display core (DCN)
# crashes with a divide-by-zero during dm_hw_init:
#   dcn401_get_memclk_states_from_smu ... divide error
# Disabling the display core (amdgpu.dc=0) avoids this on headless cards.
# Harmless on consumer cards that are also headless (no monitor attached).
echo "options amdgpu dc=0" > /etc/modprobe.d/amdgpu.conf
update-initramfs -u -k all

# Reload the freshly built DKMS module when the old one is not in use, so a
# host that booted with a too-old in-tree amdgpu (e.g. "Fatal error during GPU
# init" on MI350P with a 6.8 kernel) comes up without a reboot.
if lsmod | grep -q '^amdgpu '; then
    log "Reloading the amdgpu kernel module"
    if modprobe -r amdgpu 2>/dev/null && modprobe amdgpu 2>/dev/null; then
        echo "amdgpu reloaded: $(ls /dev/dri 2>/dev/null | tr '\n' ' ')"
    else
        echo "amdgpu is in use — reboot to load the new DKMS driver."
    fi
fi

# --- Docker ---------------------------------------------------------------
# Remove conflicting packages, then install the official Docker CE repo.
for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker \
           containerd runc; do
    apt-get remove -y "$pkg" || true
done

apt-get update -y
apt-get install -y ca-certificates curl

install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc

echo \
  "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu \
  ${CODENAME} stable" | \
  tee /etc/apt/sources.list.d/docker.list > /dev/null

apt-get update -y
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin \
                   docker-compose-plugin

systemctl enable --now docker

# --- Build the gpu-stress ROCm image --------------------------------------
# Pick the newest rocm/pytorch tag that matches the installed ROCm version and
# the host's Ubuntu release, so userspace and kernel driver stay in lockstep.
ROCM_IMAGE="${ROCM_IMAGE:-}"
if [ -z "${ROCM_IMAGE}" ] && command -v python3 >/dev/null 2>&1; then
    ROCM_IMAGE="$(python3 - "${ROCM_VERSION}" "${CODENAME}" <<'PY' || true
import json, sys, urllib.request

rocm, codename = sys.argv[1], sys.argv[2]
ubuntu = {"noble": "ubuntu24.04", "jammy": "ubuntu22.04",
          "resolute": "ubuntu26.04"}.get(codename, "ubuntu" + codename)
tags, url = [], ("https://hub.docker.com/v2/repositories/rocm/pytorch/tags"
                 "?page_size=100&ordering=last_updated")
while url and len(tags) < 1000:
    with urllib.request.urlopen(url, timeout=30) as fh:
        data = json.load(fh)
    tags += [t["name"] for t in data["results"]]
    url = data.get("next")

best = None
for tag in tags:
    if not tag.startswith("rocm%s_" % rocm) or ubuntu not in tag:
        continue
    if "pytorch_release_" not in tag:
        continue
    try:
        version = tuple(int(x) for x in tag.rsplit("pytorch_release_", 1)[1].split("."))
    except ValueError:
        continue
    if best is None or version > best[0]:
        best = (version, tag)
print("rocm/pytorch:" + best[1] if best else "")
PY
)"
fi
ROCM_IMAGE="${ROCM_IMAGE:-rocm/pytorch:latest}"
log "Building gpu-stress-rocm from ${ROCM_IMAGE}"

cd "$(dirname "$0")/.."
docker build -f gpu-stress/Dockerfile.rocm --build-arg ROCM_IMAGE="${ROCM_IMAGE}" \
    -t gpu-stress-rocm .

echo "=== AMD install complete (ROCm ${ROCM_VERSION}, amdgpu ${AMDGPU_VERSION}) ==="
echo "Reboot if the amdgpu driver was already loaded, then run:"
echo "  docker run --rm --privileged --device=/dev/kfd --device=/dev/dri \\"
echo "    --security-opt seccomp=unconfined --group-add video --group-add render \\"
echo "    -v \"\$PWD/stress-logs:/workspace/gpu-stress/stress-logs\" \\"
echo "    gpu-stress-rocm --duration 2h"
echo "(--privileged enables the PCIe AER + kernel log monitors; without it the"
echo " burn and the peer-to-peer phase still run, but those monitors are blind.)"
