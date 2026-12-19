RB-205: GPU starved by the CPU (data loader bottleneck)

Symptoms
GPU utilization low (under 40%) while the node's CPU is saturated (over 90%). Training or inference is much slower than expected. VRAM use is normal.

Diagnosis
The input pipeline can't feed the GPU: too few DataLoader workers, heavy augmentation or decoding on the CPU, or slow storage. On cloud machines, a GPU paid by the hour sitting idle costs money.

Fix
Raise num_workers, enable pin_memory, prefetch, move augmentation to the GPU, or cache decoded data. Moving the job to another GPU or renting more GPUs does not help: the bottleneck is the CPU.
