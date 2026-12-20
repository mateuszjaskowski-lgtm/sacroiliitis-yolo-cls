"""Audit label-based metrics from aggregate matrices using the standard library."""

from collections import defaultdict
from csv import DictReader
from math import isclose
from pathlib import Path
from statistics import mean


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as source:
        return list(DictReader(source))


def metrics(matrix):
    rows = list(map(sum, matrix))
    cols = list(map(sum, zip(*matrix)))
    total = sum(rows)
    diagonal = sum(matrix[i][i] for i in range(5))
    distance = sum(abs(i-j)*matrix[i][j] for i in range(5) for j in range(5))
    hard_errors = sum(matrix[i][j] for i in range(5) for j in range(5) if abs(i-j)>1)
    squared = sum((i-j)**2*matrix[i][j] for i in range(5) for j in range(5))
    expected_squared = sum((i-j)**2*rows[i]*cols[j]/total for i in range(5) for j in range(5))
    return {
        'accuracy': diagonal/total,
        'QWK': 1-squared/expected_squared,
        'MAE': distance/total,
        'severe_error_rate': hard_errors/total,
        'balanced_accuracy': mean(matrix[i][i]/rows[i] for i in range(5)),
    }


def audit(base=None):
    base = Path(base) if base else Path(__file__).resolve().parents[1]/'results'
    matrices = {}
    for row in read_csv(base/'confusion_counts.csv'):
        group = row['architecture'], int(row['seed']), row['split']
        matrix = matrices.setdefault(group, [[None]*5 for _ in range(5)])
        i, j, count = (int(row[k]) for k in ('reference_grade','predicted_grade','count'))
        if matrix[i][j] is not None or count < 0:
            raise ValueError(f'Invalid cell {(group, i, j)}')
        matrix[i][j] = count
    counts = {r['split']: [int(r[str(i)]) for i in range(5)] for r in read_csv(base/'cohort_grade_counts.csv')}
    aggregated = defaultdict(list)
    for (architecture, seed, split), matrix in matrices.items():
        observed = list(map(sum, matrix))
        if observed != counts[split]:
            raise ValueError(f'Unexpected class totals for {(architecture,seed,split)}')
        for metric, estimate in metrics(matrix).items():
            aggregated[architecture,split,metric].append(estimate)
    expected = read_csv(base/'hierarchical_metrics_95CI.csv')
    checked = 0
    for row in expected:
        key = row['architecture'], row['split'], row['metric']
        if key not in aggregated:
            continue
        values = aggregated[key]
        point = mean(values)
        if len(values) != 5 or not isclose(point, float(row['estimate']), abs_tol=1e-12):
            raise AssertionError(f'Mismatch for {key}: {point} vs {row["estimate"]}')
        if row['split'] == 'test' and row['metric'] in ('accuracy','QWK'):
            print(f'{row["architecture"]:11} {row["metric"]:8} {point:.6f} '
                  f'(archived 95% CI {float(row["CI_low"]):.6f} to {float(row["CI_high"]):.6f})')
        checked += 1
    if checked != 20 or len(matrices)!=20:
        raise AssertionError(f'Incomplete coverage: {checked} estimates, {len(matrices)} matrices')
    return checked


if __name__ == '__main__':
    print(f'PASS: {audit()} aggregate estimates verified; patient-resampled intervals were not recalculated.')
