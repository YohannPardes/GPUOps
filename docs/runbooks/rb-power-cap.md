RB-204: Power cap throttling

Symptoms
Power draw pinned at the GPU's power limit with the throttle reason sw_power_cap, while the temperature is normal. Throughput is below target although utilization is high.

Diagnosis
This is the card working as configured, not a fault of the hardware. Check whether the power limit was lowered (nvidia-smi -pl) or whether the power supply limits the card.

Fix
Raise the power limit back to the card's default if the power supply and cooling allow it, or accept the lower throughput. Do not cancel jobs or rent cloud capacity for it.
