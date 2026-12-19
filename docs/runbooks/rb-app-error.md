RB-207: Job failed on an error in its own code

Symptoms
A job exits with a Python traceback that ends in an ordinary exception (KeyError, ValueError, FileNotFoundError, AssertionError) and no CUDA error. GPU telemetry was normal.

Diagnosis
This is a bug or a bad input in the job, not an infrastructure problem. Read the last lines of the log for the exception and the line that raised it.

Fix
Tell the job's owner with the exception. Do not move the job, rent capacity or stop nodes: it will fail again the same way anywhere.
