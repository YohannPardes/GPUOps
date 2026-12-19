RB-202: GPU memory leak

Symptoms
VRAM use grows steadily over minutes or hours while utilization stays flat and no new job started. Nothing has crashed yet, but the trend will reach the card's capacity.

Diagnosis
Plot memory used over the last 15 to 60 minutes: a near-linear rise is a leak, a plateau is normal caching. Common causes are tensors kept in Python lists (for example losses kept without .item()), growing caches in inference servers, and references held by hooks.

Fix
Fix the code that keeps references; call torch.cuda.empty_cache only as a stopgap. Schedule a restart of the job at its next checkpoint before it reaches the limit. Adding hardware does not fix a leak.
