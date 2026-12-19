RB-206: Node stopped reporting

Symptoms
No telemetry from a node for longer than the heartbeat timeout. The node shows as offline in the fleet view, and its jobs stop reporting progress.

Diagnosis
Check whether the machine is up (ping, SSH), whether the node agent process is running, and whether the network between the node and the control plane works. For a rented cloud node, check the provider's console: the machine may have been preempted or stopped.

Fix
Restart the node agent or the machine. For a local machine never stop or deprovision it from GPUOps; for a cloud node, a stop is only worth proposing when it can't be recovered, since it may still bill.
