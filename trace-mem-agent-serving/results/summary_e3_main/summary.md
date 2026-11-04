Rates and fractions in %. Latencies in seconds.

| mode | mix | k | tasks_per_min | completion_rate | req_p95_s | queue_p95_s | task_p95_s | kv_demand_peak | wasted_frac |
|---|---|---|---|---|---|---|---|---|---|
| unified | dev_long | 1 | 0.56 | 100.0 | 36.27 | 33.58 | 575.92 | 48.7 | 0.0 |
| unified | dev_long | 2 | 0.56 | 100.0 | 46.78 | 37.76 | 304.07 | 80.8 | 0.0 |
| unified | dev_long | 4 | 0.22 | 15.8 | 38.57 | 25.04 | 283.32 | 100.6 | 84.6 |
| unified | dev_long | 8 | 0.0 | 0.8 | nan | 19.15 | 84.67 | 0.0 | 0.0 |
| unified | dev_mixed | 1 | 1.56 | 100.0 | 34.21 | 32.3 | 295.9 | 49.7 | 0.0 |
| unified | dev_mixed | 2 | 1.44 | 100.0 | 39.09 | 31.8 | 270.63 | 84.0 | 0.0 |
| unified | dev_mixed | 4 | 1.67 | 57.1 | 35.28 | 21.35 | 281.93 | 100.9 | 57.5 |
| unified | dev_mixed | 8 | 0.0 | 1.5 | nan | 19.21 | 73.45 | 0.0 | 0.0 |
| unified | dev_short | 1 | 5.11 | 100.0 | 22.11 | 20.57 | 236.0 | 24.9 | 0.0 |
| unified | dev_short | 2 | 6.56 | 100.0 | 16.49 | 13.9 | 178.31 | 49.1 | 0.0 |
| unified | dev_short | 4 | 5.56 | 100.0 | 22.92 | 12.25 | 209.0 | 90.2 | 0.0 |
| unified | dev_short | 8 | 0.0 | 1.5 | nan | 19.16 | 58.43 | 0.0 | 0.0 |

Best K per mix:

   mode       mix  best_k  tasks_per_min_at_best  completion_rate_at_best  smallest_k_within_5pct_of_peak_throughput
unified  dev_long       1                   0.56                      1.0                                          1
unified dev_mixed       1                   1.56                      1.0                                          4
unified dev_short       2                   6.56                      1.0                                          2