---
title: "GPUs in Docker on Linux: NVIDIA Container Toolkit, docker run --gpus, NVIDIA_VISIBLE_DEVICES"
kind: documentation
source: nvidia
url: https://github.com/NVIDIA/cloud-native-docs/blob/main/container-toolkit/install-guide.md
license: "Apache-2.0 (NVIDIA cloud-native-docs), adapted; one note from the PyTorch README (BSD-3-Clause)"
retrieved: 2026-12-19
---

# GPUs in Docker on Linux: the NVIDIA Container Toolkit

Containers do not see GPUs by default. The **NVIDIA Container Toolkit** makes the host's NVIDIA driver and GPUs available inside containers for Docker, containerd, CRI-O and Podman. The driver is installed on the **host**; the container brings CUDA libraries (for example PyTorch wheels or `nvidia/cuda` images) but uses the host driver, so the host driver must be new enough for the container's CUDA version.

## Install (Ubuntu/Debian)

Prerequisite: the NVIDIA GPU driver installed on the host (NVIDIA recommends the distribution's package manager).

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

RHEL/Fedora/Amazon Linux use the `.repo` file from `https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo` with `dnf`; openSUSE uses `zypper`.

## Configure Docker

```bash
sudo nvidia-ctk runtime configure --runtime=docker   # edits /etc/docker/daemon.json
sudo systemctl restart docker
```

Rootless Docker: `nvidia-ctk runtime configure --runtime=docker --config=$HOME/.config/docker/daemon.json`, `systemctl --user restart docker`, then `sudo nvidia-ctk config --set nvidia-container-cli.no-cgroups --in-place`. containerd (Kubernetes) and CRI-O have `--runtime=containerd` / `--runtime=crio`; Podman should use CDI.

## Run containers with GPUs

```bash
docker run --rm --gpus all nvidia/cuda nvidia-smi                 # all GPUs
docker run --rm --gpus 2 nvidia/cuda nvidia-smi                   # any 2 GPUs
docker run --rm --gpus '"device=1,2"' nvidia/cuda nvidia-smi      # GPUs 1 and 2 (note the quoting)
docker run --rm --gpus device=GPU-18a3e86f-4c0e-cd9f-59c3-55488c4b0c24 nvidia/cuda nvidia-smi   # by UUID
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=1,2 nvidia/cuda nvidia-smi          # env-var form
```

`--gpus` exists since Docker 19.03. With the `NVIDIA_VISIBLE_DEVICES` form you may need `--runtime=nvidia` unless it is the default runtime.

`NVIDIA_VISIBLE_DEVICES` values: a comma-separated list of indexes or UUIDs; `all` (default in the NVIDIA CUDA base images); `none` (no GPU but driver capabilities enabled); `void`, empty or unset (behaves like plain `runc`: no GPUs, no capabilities).

## Driver capabilities

`NVIDIA_DRIVER_CAPABILITIES` controls which driver libraries are mounted: `compute` (CUDA, OpenCL), `utility` (`nvidia-smi` and NVML), `video`, `graphics`, `display`, `compat32`, or `all`. Default when unset: `utility,compute`. Setting it **replaces** the default, so list everything you need. A monitoring container that reads NVML needs `utility`. With `--gpus`: `--gpus 'all,"capabilities=compute,utility"'`.

## Troubleshooting

- Docker refuses `--gpus` with an error about not being able to select a device driver with GPU capabilities: the toolkit is not installed, or `nvidia-ctk runtime configure` / the Docker restart was skipped.
- `nvidia-smi` missing inside the container: `utility` capability not enabled.
- Containers losing GPU access with "Failed to initialize NVML: Unknown Error" after `systemctl daemon-reload`: a known issue on systems using the systemd cgroup driver; see NVIDIA's troubleshooting page.
- PyTorch DataLoader workers crashing in a container: PyTorch uses shared memory to pass data between worker processes, and Docker's default is too small for multi-worker loading; the PyTorch README says to raise it with `--ipc=host` or `--shm-size` (e.g. `docker run --gpus all --rm -ti --ipc=host pytorch/pytorch:latest`).

## Sources

- NVIDIA Container Toolkit install guide (Apache-2.0): https://github.com/NVIDIA/cloud-native-docs/blob/main/container-toolkit/install-guide.md
- NVIDIA Container Toolkit "Specialized Configurations with Docker" (GPU enumeration, driver capabilities; Apache-2.0): https://github.com/NVIDIA/cloud-native-docs/blob/main/container-toolkit/docker-specialized.md
- NVIDIA Container Toolkit repository: https://github.com/NVIDIA/nvidia-container-toolkit
- PyTorch README, Docker image section (shared memory; BSD-3-Clause): https://github.com/pytorch/pytorch/blob/main/README.md
