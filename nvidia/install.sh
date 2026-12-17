#!/usr/bin/env bash
# NVIDIA driver + CUDA + Docker install for the gpu-stress test.
#
# Resolves the newest open-kernel-module driver from the graphics-drivers PPA
# and the newest CUDA toolkit from the CUDA repo (override with NVIDIA_DRIVER /
# CUDA_TOOLKIT), installs Docker + the NVIDIA container toolkit, then builds
# the vendor-neutral gpu-stress image from the newest nvcr.io/nvidia/pytorch
# tag.
#
# Run as root:
#
#   sudo bash install.sh
set -euo pipefail

. /etc/os-release
CODENAME="${VERSION_CODENAME:-noble}"
ARCH="$(dpkg --print-architecture)"

log() { printf '\n=== %s\n' "$*"; }

log "Installing prerequisites"
apt-get update -y
apt-get install -y ca-certificates curl gnupg software-properties-common

# --- Driver ---------------------------------------------------------------
log "Adding the graphics-drivers PPA"
add-apt-repository -y ppa:graphics-drivers/ppa
apt-get update -y

# Newest open kernel-module driver published in the PPA.
DRIVER_PKG="${NVIDIA_DRIVER:-}"
if [ -z "${DRIVER_PKG}" ]; then
    DRIVER_PKG="$(apt-cache search --names-only '^nvidia-driver-[0-9]+-open$' \
        | awk '{print $1}' | sort -V | tail -n 1)"
fi
if [ -z "${DRIVER_PKG}" ]; then
    DRIVER_PKG="$(ubuntu-drivers devices 2>/dev/null \
        | awk '/recommended/ {print $3; exit}')"
fi
[ -n "${DRIVER_PKG}" ] || { echo "no NVIDIA driver package found" >&2; exit 1; }
log "Installing ${DRIVER_PKG}"
apt-get install -y "${DRIVER_PKG}"

# --- CUDA toolkit ---------------------------------------------------------
case "${CODENAME}" in
    noble) CUDA_REPO="ubuntu2404" ;;
    jammy) CUDA_REPO="ubuntu2204" ;;
    *)     CUDA_REPO="ubuntu2404" ;;
esac
log "Adding the CUDA repo (${CUDA_REPO})"
curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_REPO}/x86_64/cuda-keyring_1.1-1_all.deb" \
    -o /tmp/cuda-keyring.deb
dpkg -i /tmp/cuda-keyring.deb
apt-get update -y

CUDA_PKG="${CUDA_TOOLKIT:-}"
if [ -z "${CUDA_PKG}" ]; then
    CUDA_PKG="$(apt-cache search --names-only '^cuda-toolkit-[0-9]+-[0-9]+$' \
        | awk '{print $1}' | sort -V | tail -n 1)"
fi
CUDA_PKG="${CUDA_PKG:-cuda-toolkit}"
log "Installing ${CUDA_PKG}"
apt-get install -y "${CUDA_PKG}"

# --- Docker ---------------------------------------------------------------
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

# --- NVIDIA container toolkit ---------------------------------------------
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update -y
apt-get install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl daemon-reload
systemctl enable --now docker
systemctl restart docker

# --- Build the gpu-stress image -------------------------------------------
# Newest nvcr.io/nvidia/pytorch tag (YY.MM-py3) from the NGC registry.
PYTORCH_IMAGE="${PYTORCH_IMAGE:-}"
if [ -z "${PYTORCH_IMAGE}" ] && command -v python3 >/dev/null 2>&1; then
    PYTORCH_IMAGE="$(python3 - <<'PY' || true
import json, re, urllib.request

token = json.load(urllib.request.urlopen(
    "https://nvcr.io/token?service=registry&scope=repository:nvidia/pytorch:pull",
    timeout=30))["token"]
req = urllib.request.Request(
    "https://nvcr.io/v2/nvidia/pytorch/tags/list?n=2000",
    headers={"Authorization": "Bearer " + token})
tags = json.load(urllib.request.urlopen(req, timeout=30)).get("tags", [])
releases = [t for t in tags if re.fullmatch(r"\d{2}\.\d{2}-py3", t)]
releases.sort(key=lambda t: tuple(int(x) for x in t.split("-")[0].split(".")))
print("nvcr.io/nvidia/pytorch:" + releases[-1] if releases else "")
PY
)"
fi
PYTORCH_IMAGE="${PYTORCH_IMAGE:-nvcr.io/nvidia/pytorch:26.01-py3}"
log "Building gpu-stress from ${PYTORCH_IMAGE}"

cd "$(dirname "$0")/.."
docker build -f gpu-stress/Dockerfile.nvidia --build-arg PYTORCH_IMAGE="${PYTORCH_IMAGE}" \
    -t gpu-stress .

echo "=== NVIDIA install complete (${DRIVER_PKG}, ${CUDA_PKG}) ==="
echo "Run:"
echo "  docker run --rm --privileged --gpus all \\"
echo "    -v \"\$PWD/stress-logs:/workspace/gpu-stress/stress-logs\" \\"
echo "    gpu-stress --duration 2h"
echo "(--privileged enables the PCIe AER + kernel log monitors; without it the"
echo " burn and the peer-to-peer phase still run, but those monitors are blind.)"
