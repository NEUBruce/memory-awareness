Rates and fractions in %. Latencies in seconds.

| mode | mix | k | tasks_per_min | completion_rate | req_p95_s | queue_p95_s | task_p95_s | kv_demand_peak | wasted_frac |
|---|---|---|---|---|---|---|---|---|---|
| static | dev_mixed | 1 | 2.0 | 100.0 | 26.81 | 25.48 | 282.64 | 42.6 | 0.0 |
| static | dev_mixed | 2 | 2.4 | 93.8 | 24.19 | 19.23 | 210.23 | 77.5 | 26.6 |
| static | dev_mixed | 4 | 4.0 | 64.4 | 16.17 | 7.56 | 137.44 | 95.7 | 49.0 |
| static | dev_mixed | 8 | 0.0 | 0.0 | nan | 0.01 | nan | nan | nan |

Best K per mix:

  mode       mix  best_k  tasks_per_min_at_best  completion_rate_at_best  smallest_k_within_5pct_of_peak_throughput
static dev_mixed       1                    2.0                      1.0                                          4