# Exploratory: how written-carry models use their carry bits

Post hoc (scripts/carry_rule.py). Every test problem (400 per cascade), each of the 4 carry bits flipped in turn, then the model writes the sum greedily. Share of flips (%) where the whole sum equals:

- **clamp rule**: digit i = clamp(a_i + b_i + w[i-1] - 10 w[i], 0, 9), leading digit w[3], with w the flipped carry bits;
- **implied**: digit i = (a_i + b_i + w[i-1]) mod 10, leading digit w[3] (Experiment 3's 'follows');
- **true**: the correct sum (the model ignored the flip).

The rule was read off examples from the seen, 48,000, seed 1 run; the other runs check it.

| Regime | Run | Flips | Clamp rule | Implied | True |
| --- | --- | ---: | ---: | ---: | ---: |
| seen | b2-l1-B12000-lr0.0003-s1-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B12000-lr0.0003-s2-carries | 8,000 | 99.9 | 0.3 | 0.2 |
| seen | b2-l1-B12000-lr0.0003-s3-carries | 8,000 | 98.1 | 0.2 | 0.1 |
| seen | b2-l1-B12000-lr0.0003-s4-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B12000-lr0.0003-s5-carries | 8,000 | 98.0 | 0.2 | 0.1 |
| seen | b2-l1-B24000-lr0.0003-s1-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B24000-lr0.0003-s2-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B24000-lr0.0003-s3-carries | 8,000 | 96.5 | 0.2 | 0.2 |
| seen | b2-l1-B24000-lr0.0003-s4-carries | 8,000 | 96.9 | 0.1 | 0.2 |
| seen | b2-l1-B24000-lr0.0003-s5-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B48000-lr0.0003-s1-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B48000-lr0.0003-s2-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| seen | b2-l1-B48000-lr0.0003-s3-carries | 8,000 | 99.3 | 0.2 | 0.4 |
| seen | b2-l1-B48000-lr0.0003-s4-carries | 8,000 | 89.7 | 0.1 | 0.2 |
| seen | b2-l1-B48000-lr0.0003-s5-carries | 8,000 | 97.2 | 0.2 | 0.1 |
| unseen | b2-l1-B48000-lr0.0003-s1-c1-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| unseen | b2-l1-B48000-lr0.0003-s2-c1-carries | 8,000 | 100.0 | 0.3 | 0.2 |
| unseen | b2-l1-B48000-lr0.0003-s3-c1-carries | 8,000 | 99.0 | 0.2 | 0.7 |
| unseen | b2-l1-B48000-lr0.0003-s4-c1-carries | 8,000 | 89.3 | 0.1 | 0.2 |
| unseen | b2-l1-B48000-lr0.0003-s5-c1-carries | 8,000 | 95.7 | 0.2 | 0.1 |

Clamp rule over 20 runs: mean 98.0%, min 89.3%.
