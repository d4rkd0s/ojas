# llama-bench reference (prefill only, upstream llama.cpp ff6b8d1 built by workstream F, native CPU), box Xeon Platinum 8259CL 2 cores/4 threads, 2026-11-18 ~17:20 UTC, under /tmp/ojas-cpu.lock; other untimed jobs were running
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       1 |           pp512 |        203.89 ± 5.11 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       1 |          pp2048 |        154.64 ± 3.08 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 |           pp512 |       389.49 ± 15.13 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       2 |          pp2048 |        210.48 ± 0.95 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       4 |           pp512 |       156.56 ± 33.63 |
| llama 256M Q8_0                | 136.40 MiB |   134.52 M | CPU        |       4 |          pp2048 |        355.05 ± 0.06 |
build: ff6b8d1 (1)
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       1 |           pp512 |        299.29 ± 0.30 |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       1 |          pp2048 |        208.41 ± 0.03 |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       2 |           pp512 |        560.19 ± 2.06 |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       2 |          pp2048 |        389.69 ± 0.25 |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       4 |           pp512 |        629.29 ± 0.58 |
| llama 256M Q4_0                |  85.77 MiB |   134.52 M | CPU        |       4 |          pp2048 |       205.22 ± 23.19 |
build: ff6b8d1 (1)
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       1 |           pp512 |         78.94 ± 0.18 |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       1 |          pp2048 |         62.60 ± 2.64 |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       2 |           pp512 |        150.77 ± 8.81 |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       2 |          pp2048 |        127.44 ± 0.10 |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       4 |           pp512 |        172.81 ± 0.00 |
| llama 3B Q8_0                  | 366.80 MiB |   361.82 M | CPU        |       4 |          pp2048 |       104.58 ± 28.47 |
build: ff6b8d1 (1)
BENCH_DONE

# llama-cpp-python 0.3.37 (this study scorer), nano Q8_0, 512-token prompt, prefill only, by OMP_WAIT_POLICY
ACTIVE smollm2-135M-instruct-Q8_0.gguf t 4 prefill ms [1640, 1640, 1661] tok/s 308
ACTIVE smollm2-135M-instruct-Q8_0.gguf t 1 prefill ms [3618, 3598, 3601] tok/s 140
PASSIVE smollm2-135M-instruct-Q8_0.gguf t 4 prefill ms [2329, 2481, 2395] tok/s 217
PASSIVE smollm2-135M-instruct-Q8_0.gguf t 1 prefill ms [3683, 3894, 3764] tok/s 137
unset smollm2-135M-instruct-Q8_0.gguf t 4 prefill ms [1789, 2359, 2214] tok/s 282
unset smollm2-135M-instruct-Q8_0.gguf t 1 prefill ms [3949, 3869, 3771] tok/s 134
OMP_TEST_DONE
