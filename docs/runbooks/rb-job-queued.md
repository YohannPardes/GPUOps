RB-209: Job stuck in the queue

Symptoms
A job stays queued for a long time while other jobs run, or its placement reason says it does not fit.

Diagnosis
Read the job's placement reason. "Queue" means it may fit later: the GPUs it fits on are busy with jobs of equal or higher importance, or with jobs that cannot checkpoint. "Reject" means no GPU of the fleet has enough memory for its estimated_vram_gb plus the reserve kept free on every GPU, and it does not allow the cloud. Check that the VRAM estimate is per GPU and not for the whole job, and that the number of GPUs it asks for exists on one node.

Fix
Lower the VRAM estimate if it was too high, ask for fewer GPUs, or make the job checkpointable so it can share. If it is urgent, ask a person to raise its importance (this needs approval). If no owned GPU can ever hold it, resubmit it with allow_cloud: true and accept the cloud approval.
