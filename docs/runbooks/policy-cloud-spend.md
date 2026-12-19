POL-03: Cloud spend

When work goes to the cloud
A job goes to a rented cloud GPU only when it allows it (allow_cloud: true) and no GPU of the owned fleet can hold it. Owned GPUs are always tried first. A job may cap its own price with max_cost_per_hour.

Limits
The fleet-wide limits are in the cloud section of fleet.yaml: the most cloud nodes rented at once (max_nodes), the most they may cost together per hour (max_cost_per_hour), and how long an idle cloud node is kept before it is stopped (idle_stop_minutes). A rental that would break a limit is refused, even with approval.

Approval
Renting a node and running a job on the cloud always need a person's approval, in Telegram or through the API. GPUOps proposes the offer with its price; it never rents on its own. Stop cloud nodes that are idle; do not keep one rented in case work arrives.
