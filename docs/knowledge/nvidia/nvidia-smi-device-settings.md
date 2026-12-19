---
title: "nvidia-smi: changing GPU settings (power limit -pl, persistence -pm, ECC, clocks, reset, compute mode, MIG, driver model)"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized in our own words with a link"
retrieved: 2026-12-19
---

# nvidia-smi: changing GPU settings

These "device modification" options of nvidia-smi need root (Linux) or administrator rights (Windows). Without `-i <id>` they apply to **all** GPUs. Summary of the nvidia-smi manual page, driver 620.73.04.

## Power limit: -pl / --power-limit

```bash
nvidia-smi -q -d POWER            # shows current, default, min and max power limit
sudo nvidia-smi -i 0 -pl 450      # set GPU 0's limit to 450 W
```

- The value is in watts (integers or decimals) and must lie between the Min and Max Power Limit that nvidia-smi reports for that GPU.
- A lower limit makes the GPU run at lower clocks under heavy load; nvidia-smi then reports the "SW Power Cap" clock event reason. That is the card working as configured, not a fault.
- `--scope` (`-sc`) selects which limit to set on systems with power steering (0 = GPU ceiling, 1 = whole module such as Grace Hopper/Grace Blackwell trays, 2 = GPU base power).
- The setting is not documented as persistent across reboots; reapply it at boot (for example from a systemd unit or a scheduled task) if you rely on it.

Typical uses: cap a 575 W RTX 5090 or 450 W RTX 4090 in a desktop to reduce heat and noise, or to stay within a power supply's budget. Expect lower throughput on compute-bound jobs (general guidance: measure your own job before and after).

## Persistence mode: -pm

```bash
sudo nvidia-smi -pm 1
```

Keeps the NVIDIA driver loaded when no client (X server, CUDA program, nvidia-smi) is running, which avoids driver load latency when a CUDA program starts. Linux only. It takes effect immediately but resets to Disabled after every reboot. With persistence mode off, Linux also resets volatile ECC counters every time the driver unloads.

## ECC mode: -e, and resetting ECC counters: -p

- `sudo nvidia-smi -e 1` (or `0`) enables or disables ECC. It takes effect after the next reboot and is persistent. Enabling ECC reduces usable memory by a few percent.
- `sudo nvidia-smi -p 0` resets volatile counters, `-p 1` aggregate counters (clearing aggregate counts is not supported on Ampere and newer).

## Locking and resetting clocks: -lgc, -lmc, -rgc, -rmc

```bash
sudo nvidia-smi -i 0 -lgc 1500,1500   # lock GPU clock to 1500 MHz (Volta and newer)
sudo nvidia-smi -i 0 -rgc             # reset GPU clocks to default
sudo nvidia-smi -i 0 -lmc 5100,5100   # lock memory clock
sudo nvidia-smi -i 0 -rmc             # reset memory clocks
```

Locked clocks give repeatable benchmark numbers. `-ac` (applications clocks) is deprecated in favour of `-lgc`/`-lmc`. On Hopper, use `--lock-memory-clocks-deferred` instead of `-lmc`.

Undervolting: nvidia-smi has no general voltage control. The only voltage/frequency curve option in this driver (`-svfd`, a negative frequency offset on the VF curve) is for Rubin and newer GPUs. On GeForce cards undervolting is usually done with third-party overclocking tools (outside NVIDIA's documented tooling); for fleet use, the supported knobs are the power limit and locked clocks.

## GPU reset: -r

```bash
sudo nvidia-smi -r -i 0
```

- Clears the GPU's hardware and software state without rebooting, typically after a double-bit ECC error or a pending row remap.
- No process may be using the GPU (CUDA apps, X server, other monitoring tools such as another nvidia-smi or a GPUOps NVML collector).
- From Ampere on, NVLink-connected GPUs can be reset individually (on NVSwitch systems Fabric Manager is needed on Ampere, not on Hopper and later).
- `-r bus` requests a bus reset (SBR) where supported (Linux).
- On Windows, a "reset" is a driver restart of the selected GPUs (they are disabled and re-enabled).
- NVIDIA does not guarantee the reset works in every case; verify the GPU's health afterwards and power-cycle the node if it is still unhealthy.

## Compute mode: -c

`sudo nvidia-smi -i 0 -c EXCLUSIVE_PROCESS` allows one CUDA context per GPU (useful to stop two jobs sharing a GPU by accident); `-c DEFAULT` allows many; `PROHIBITED` allows none. Resets to Default after reboot.

## MIG: -mig

`sudo nvidia-smi -i 0 -mig 1` enables Multi-Instance GPU mode on supported data center GPUs (A100, H100 and newer data center parts); GPU instances are then created with `nvidia-smi mig -cgi ...`. GeForce cards do not support MIG.

## Driver model on Windows: -dm / -fdm

`nvidia-smi -dm TCC` / `-dm WDDM` (or `-fdm` to force when a display is attached) switches the Windows driver model; a driver restart, or a reboot, applies it. See the Windows WDDM/TCC page.

## Other settings

- `-gtt` sets a GPU target temperature on supported devices (limits from `-q -d SUPPORTED_GPU_TARGET_TEMP`).
- `-am 1` enables GPU accounting (per-process usage over the process lifetime), read with `--query-accounted-apps`.

## Sources

- nvidia-smi manual page, driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- ML Engineering book (CC BY-SA 4.0), GPU reset usage: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/nvidia/debug.md
