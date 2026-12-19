RB-203: Thermal throttling

Symptoms
GPU temperature at 85 C or more, clocks lowered, and throttle reasons sw_thermal_slowdown or hw_thermal_slowdown. Jobs run slower than usual without failing.

Diagnosis
Find which GPU is hot: on multi-GPU servers one card often runs hotter because of its slot or a failing fan. Compare it with its neighbours running the same work. Check fan speed and room temperature.

Fix
Improve airflow, clean the heatsink, raise the fan curve or lower the power limit of the hot GPU. Move the job to a cooler GPU if it can be checkpointed. Do not cancel the job: it still makes progress.
