# Leakage summary

118564 windows. Similarity = share of a window's canonical 16-mers found in another window (both strands). Homology groups link windows with similarity >= 0.3; largest groups: [1573, 148, 78, 57, 37]; 677 groups have more than one window.

### random
- train: 94852 windows, 50.0% positive
- val: 11856 windows, 50.0% positive
- test: 11856 windows, 50.0% positive
- test windows' highest similarity to train: median 0.02, 90th pct 0.11, max 1.00
- share of test windows with similarity >= 0.3: 2.8% (positives 2.0%, negatives 3.7%)
- share of test windows with similarity >= 0.5: 1.3% (positives 0.9%, negatives 1.8%)
- share of test windows with similarity >= 0.8: 0.2% (positives 0.1%, negatives 0.2%)

### chrom
- train: 101428 windows, 50.2% positive
- val: 6995 windows, 53.7% positive
- test: 10141 windows, 45.6% positive
- test windows' highest similarity to train: median 0.02, 90th pct 0.11, max 0.94
- share of test windows with similarity >= 0.3: 2.3% (positives 1.1%, negatives 3.3%)
- share of test windows with similarity >= 0.5: 1.1% (positives 0.4%, negatives 1.7%)
- share of test windows with similarity >= 0.8: 0.1% (positives 0.0%, negatives 0.2%)

### homology
- train: 94852 windows, 50.6% positive
- val: 11856 windows, 50.0% positive
- test: 11856 windows, 44.8% positive
- test windows' highest similarity to train: median 0.02, 90th pct 0.18, max 0.30
- share of test windows with similarity >= 0.3: 0.0% (positives 0.0%, negatives 0.0%)
- share of test windows with similarity >= 0.5: 0.0% (positives 0.0%, negatives 0.0%)
- share of test windows with similarity >= 0.8: 0.0% (positives 0.0%, negatives 0.0%)
