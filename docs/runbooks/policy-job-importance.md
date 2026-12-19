POL-02: Job importance and preemption

Importance levels
Every job has an importance from 0 to 5; the default is 2. The queue runs the most important job first. Importance 5 is reserved for deadline work: it stops any lower job that can checkpoint, whatever its progress. Importance 0 is background work: it is placed last and yields to anything above it.

When a job may be stopped
Only a job that checkpoints (checkpointable: true) is ever stopped for another one. It is asked to save at its next checkpoint, then goes back to the queue. A job of importance 1 to 4 spares a lower job that is nearly done: the thresholds are in the scheduling section of config.yaml (progress at least spare_if_progress_at_least, or less than spare_if_remaining_under_minutes left). A job that has just resumed is protected for resume_protection_minutes.

Who decides
Users choose the importance when they submit a job. Changing the importance of a job that is already queued or running always needs a person's approval, because it can stop someone else's work. Ask the fleet owner before using importance 5.
