RB-201: CUDA out of memory

Symptoms
A job exits with "CUDA out of memory", "torch.OutOfMemoryError" or "CUDA error: out of memory". VRAM use on its GPU was at or near the card's total just before the failure.

Diagnosis
Check what else held VRAM on the same GPU at the time: another job, an inference server or a notebook. Compare the job's estimated VRAM with the free VRAM when it started. A failure right after startup points to a batch size or model that is too large for the card; a failure after hours points to fragmentation or a leak.

Fix
Retry the job with an exclusive GPU, a smaller batch size, gradient accumulation, mixed precision or activation checkpointing. Renting a bigger cloud GPU only helps when the model itself can't fit; it does not fix a batch size that is too large. Never stop the node to fix an OOM.
