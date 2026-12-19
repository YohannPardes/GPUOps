Lesson: Lesson: Distinguish Between Low GPU Utilization and Job Completion

Symptoms: GPU utilization low (under 40%); VRAM use is normal

I concluded: CPU bottleneck due to insufficient data feeding to the GPU

It actually was: GPU idle because the job completed successfully

What tells them apart: GPU utilization drops to idle after job finishes; No error logs or system instability

Next time: Low GPU utilization can indicate a bottleneck, but also means the job may have finished. Always check if the job is still running or if the GPU is idle due to completion.