# Release gate (baseline: mini v1.1; compared at the baseline's coverage)

## mini v1.2.1: PASS

| check | mode | coverage | candidate | baseline | result |
|---|---|---|---|---|---|
| v1test vs baseline (slack 0.01) | matched | 96% | 0.909 | 0.908 | pass |
| v1 test >= 0.90 | matched | 96% | 0.909 | 0.908 | pass |
| v11test vs baseline (slack 0.01) | matched | 98% | 0.975 | 0.957 | pass |
| v11probe vs baseline (slack 0.01) | matched | 93% | 0.922 | 0.908 | pass |
| v12test vs baseline (slack 0.01) | matched | 89% | 0.901 | 0.738 | pass |
| v12probe vs baseline (slack 0.01) | matched | 86% | 0.919 | 0.770 | pass |

## nano v1.2.1: FAIL

| check | mode | coverage | candidate | baseline | result |
|---|---|---|---|---|---|
| v1test vs baseline (slack 0.01) | matched | 96% | 0.869 | 0.908 | FAIL |
| v1 test >= 0.90 | matched | 96% | 0.869 | 0.908 | FAIL |
| v11test vs baseline (slack 0.01) | matched | 98% | 0.946 | 0.957 | FAIL |
| v11probe vs baseline (slack 0.01) | matched | 93% | 0.825 | 0.908 | FAIL |
| v12test vs baseline (slack 0.01) | matched | 89% | 0.896 | 0.738 | pass |
| v12probe vs baseline (slack 0.01) | matched | 86% | 0.860 | 0.770 | pass |
