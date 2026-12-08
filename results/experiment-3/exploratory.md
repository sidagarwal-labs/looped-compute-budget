# Experiment 3: exploratory

## carries, seen cascades

Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):

| Budget | Arm | c0 r0 (n=400) | c1 r0 (n=246) | c1 r1 (n=154) | c2 r0 (n=273) | c2 r1 (n=5) | c2 r2 (n=122) | c3 r0 (n=306) | c3 r3 (n=94) | c4 r0 (n=400) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 24,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 48,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Written carries, mean over seeds (%). Generated from the prompt; then, on solved problems, one carry bit flipped at a time:

| Budget | Arm | Seeds | All right | Sum right, carries wrong | Carries right, sum wrong | Flipped: sum follows bits | Flipped: true sum | Flipped: other |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 2x1 | 5 | 100.0 | 0.0 | 0.0 | 0.3 | 0.2 | 99.6 |
| 24,000 | 2x1 | 5 | 100.0 | 0.0 | 0.0 | 0.3 | 0.2 | 99.5 |
| 48,000 | 2x1 | 5 | 100.0 | 0.0 | 0.0 | 0.2 | 0.2 | 99.6 |

## reversed, seen cascades

Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):

| Budget | Arm | c0 r0 (n=400) | c1 r0 (n=246) | c1 r1 (n=154) | c2 r0 (n=273) | c2 r1 (n=5) | c2 r2 (n=122) | c3 r0 (n=306) | c3 r3 (n=94) | c4 r0 (n=400) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12,000 | 2x1 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 24,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 48,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

## carries, unseen cascades

Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):

| Budget | Arm | c0 r0 (n=400) | c1 r0 (n=246) | c1 r1 (n=154) | c2 r0 (n=273) | c2 r1 (n=5) | c2 r2 (n=122) | c3 r0 (n=306) | c3 r3 (n=94) | c4 r0 (n=400) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Written carries, mean over seeds (%). Generated from the prompt; then, on solved problems, one carry bit flipped at a time:

| Budget | Arm | Seeds | All right | Sum right, carries wrong | Carries right, sum wrong | Flipped: sum follows bits | Flipped: true sum | Flipped: other |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48,000 | 2x1 | 5 | 100.0 | 0.0 | 0.0 | 0.2 | 0.3 | 99.5 |

## reversed, unseen cascades

Mean accuracy (%) by cascade c and ripple r (columns a carry passes through):

| Budget | Arm | c0 r0 (n=400) | c1 r0 (n=246) | c1 r1 (n=154) | c2 r0 (n=273) | c2 r1 (n=5) | c2 r2 (n=122) | c3 r0 (n=306) | c3 r3 (n=94) | c4 r0 (n=400) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 48,000 | 2x1 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
