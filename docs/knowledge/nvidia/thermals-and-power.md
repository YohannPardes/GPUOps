---
title: "GPU temperatures, thermal thresholds, power limits and power readings"
kind: documentation
source: nvidia
url: https://docs.nvidia.com/deploy/nvidia-smi/index.html
license: "NVIDIA copyright; summarized in our own words with a link. Cooling guidance adapted from the ML Engineering book (CC BY-SA 4.0)"
retrieved: 2026-12-19
---

# GPU temperatures, thermal thresholds, power limits and power readings

## Temperature readings and thresholds

`nvidia-smi -q -d TEMPERATURE` reports, per GPU (not every product supports every field):

- **GPU Current Temp**: average GPU temperature in °C. **GPU Current Max Temp**: hottest spot, on some devices.
- **GPU Slowdown Temp**: the temperature at which hardware starts reducing clocks to cool down (HW thermal slowdown).
- **GPU Shutdown Temp**: the temperature at which the GPU shuts down to protect itself.
- **GPU Max Operating Temp**: the temperature at which software (the driver) starts optimizing clocks (SW thermal slowdown).
- **Memory Current Temp** / memory max operating temperature: on GPUs with memory sensors (HBM data center GPUs).
- **T.Limit**: the current margin in °C below the maximum operating temperature, counting down. 0 °C or less means the GPU may lower its clocks for thermal reasons. Query it with `temperature.gpu.tlimit`.
- **GPU Target Temperature**: on supported devices, the temperature the GPU tries to hold under load (set with `nvidia-smi -gtt`).

The exact slowdown and shutdown temperatures differ per product, so read them from the GPU rather than assuming a number. In NVML they come from `nvmlDeviceGetTemperatureThreshold()` with `NVML_TEMPERATURE_THRESHOLD_SLOWDOWN`, `..._SHUTDOWN`, `..._GPU_MAX` and `..._MEM_MAX`.

## What temperature is "safe"?

There is no single official number for all GPUs. Practical guidance from the ML Engineering book: under heavy load anything below about 80 °C is probably fine, 70-75 °C is an excellent range, and throttling is likely to start around 84-90 °C. Prolonged very high temperature is likely to shorten a GPU's life.

Modern GPUs do not throttle at a hard cliff: GPU Boost continuously picks the highest stable clock that fits within temperature, power and current budgets. Below the slowdown point, a cooler GPU gains almost nothing on a power-capped workload; cooling matters when it keeps the GPU away from its slowdown point. A GPU with a badly seated heatsink or blocked airflow hits its thermal budget first and becomes a straggler.

## Power readings

`nvidia-smi -q -d POWER` and NVML report:

- **Average Power Draw**: board power averaged over the last second (Ampere except GA100, and newer).
- **Instantaneous Power Draw**: last measured board power.
- **Current Power Limit**: the limit currently enforced. **Requested Power Limit**: what software asked for. **Default Power Limit**: the factory default.
- **Min / Max Power Limit**: the range `nvidia-smi -pl` accepts.

In NVML, `nvmlDeviceGetPowerUsage()` returns milliwatts; on Ampere (except GA100) and newer it is averaged over 1 second, on GA100 and older it is instantaneous. `nvmlDeviceGetEnforcedPowerLimit()` (milliwatts) is the limit the driver enforces after all limiters, which can differ from the management limit. `nvmlDeviceGetTotalEnergyConsumption()` returns energy since the driver was loaded.

## Power limit tuning

- The fleet's default limits (from `fleet.yaml`): RTX 5090 575 W, RTX 4090 450 W, A100 80GB 400 W, H100 80GB 700 W.
- Lowering the limit (`sudo nvidia-smi -i 0 -pl <watts>`) trades throughput for less heat, noise and power; the GPU then reports SW Power Cap more often. Raising it back to the default restores performance if cooling and the power supply allow.
- A higher power spec alone does not prove a faster or more efficient GPU; compare measured work per joule.
- Undervolting (lowering voltage at a given clock) is not exposed by nvidia-smi for current GPUs; the supported controls are the power limit and clock locking (`-lgc`).

## Power supply notes for consumer cards

Each PCIe 8-pin cable from the PSU supplies up to 150 W, and the 12-pin/16-pin connectors up to about 500-600 W; low-end 6-pin up to 75 W. Use as many independent cables as the card has sockets (no pigtail splits) and a PSU with enough spare watts and stable voltage. A power-starved card can show HW Power Brake or HW Slowdown clock event reasons.

## Sources

- nvidia-smi manual page (Temperature, GPU Power Readings), driver 620.73.04: https://docs.nvidia.com/deploy/nvidia-smi/index.html
- NVML header `nvml.h` (temperature thresholds, power APIs), as vendored in NVIDIA/go-nvml: https://github.com/NVIDIA/go-nvml/blob/main/gen/nvml/nvml.h
- ML Engineering book (CC BY-SA 4.0), Cooling, Power consumption and "Supplying power to your own cards": https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
