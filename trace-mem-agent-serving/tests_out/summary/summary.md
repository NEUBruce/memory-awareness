Rates and fractions in %. Latencies in seconds.

| mode | mix | k | tasks_per_min | completion_rate | req_p95_s | queue_p95_s | task_p95_s | kv_demand_peak | wasted_frac |
|---|---|---|---|---|---|---|---|---|---|
| static | dev_long | 2 | 40.0 | 100.0 | 0.59 | 0.39 | 6.24 | 53.1 | 0.0 |
| static | dev_long | 4 | 0.0 | 0.0 | 0.3 | 0.07 | nan | 96.0 | 100.0 |
| unified | dev_long | 2 | 40.0 | 100.0 | 0.59 | 0.39 | 6.25 | 53.1 | 0.0 |
| unified | dev_long | 4 | 40.0 | 100.0 | 0.32 | 0.09 | 9.04 | 107.7 | 0.0 |

Best K per mix:

   mode      mix  best_k  tasks_per_min_at_best  completion_rate_at_best  smallest_k_within_5pct_of_peak_throughput
 static dev_long       2                   40.0                      1.0                                          2
unified dev_long       2                   40.0                      1.0                                          2