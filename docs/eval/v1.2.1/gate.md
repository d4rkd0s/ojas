# Release gate (baseline: mini v1.1)

## mini v1.2.1: FAIL

| check | candidate | baseline | result |
|---|---|---|---|
| v1 test >= 0.90 | 0.898 | n/a | FAIL |
| v1test >= baseline - 0.01 | 0.898 | 0.908 | FAIL |
| v11test >= baseline - 0.01 | 0.973 | 0.957 | pass |
| v11probe >= baseline - 0.01 | 0.899 | 0.908 | pass |
| v12test >= baseline - 0.01 | 0.920 | 0.738 | pass |
| v12probe >= baseline - 0.01 | 0.885 | 0.770 | pass |

## nano v1.2.1: FAIL

| check | candidate | baseline | result |
|---|---|---|---|
| v1 test >= 0.90 | 0.864 | n/a | FAIL |
| v1test >= baseline - 0.01 | 0.864 | 0.908 | FAIL |
| v11test >= baseline - 0.01 | 0.948 | 0.957 | pass |
| v11probe >= baseline - 0.01 | 0.820 | 0.908 | FAIL |
| v12test >= baseline - 0.01 | 0.930 | 0.738 | pass |
| v12probe >= baseline - 0.01 | 0.859 | 0.770 | pass |
