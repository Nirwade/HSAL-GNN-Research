#!/usr/bin/env python3
# How far the three models agree, on item_id + prequel_item_id (in-file pairs only, EXTERNAL books are not compared).
#   python3 compare_models.py   ->  results/agreement_pairs.csv (every pair, which models gave it, right or wrong),
#                                   results/agreement_books.csv (one row per book), results/agreement_summary.csv
import csv
import os
from collections import Counter
from itertools import combinations

from score_prequels import model_pairs, prf, truth_pairs

MODELS = ['llama3.1_8b', 'mistral', 'gemma2_9b']


def main(models=MODELS, gt_csv='ground_truth_100k.csv', out_dir='results'):
    gt = {r['item_id']: r for r in csv.DictReader(open(gt_csv, encoding='utf-8'))}
    truth = {i: truth_pairs(r) for i, r in gt.items()}
    given, said_none = {}, {}
    for m in models:
        rows = list(csv.DictReader(open(os.path.join(out_dir, f'llm_prequels_100k_{m}.csv'), encoding='utf-8')))
        given[m] = model_pairs(rows)
        said_none[m] = {r['item_id'] for r in rows if r['prequel_item_id'] == 'none'}
        assert set(given[m]) == set(gt), f'{m} does not cover the books of the ground truth'

    votes = Counter((i, p) for m in models for i, ps in given[m].items() for p in ps or ())
    expected = sum(map(len, truth.values()))
    correct = lambda pairs: sum(p in truth[i] for i, p in pairs)
    pct = lambda a, b: f'{a}/{b} ({a / b:.1%})' if b else '0/0'
    summary = [('PAIRS (item_id + prequel_item_id)', ''), ('different pairs given by at least one model', len(votes))]
    for n, name in ((3, 'given by all three models'), (2, 'given by exactly two'), (1, 'given by only one')):
        group = [x for x, v in votes.items() if v == n]
        summary += [(name, pct(len(group), len(votes))), (f'  of these correct', pct(correct(group), len(group)))]
    summary.append(('ground-truth pairs found by no model', pct(expected - correct(votes), expected)))
    for name, low in (('all three agree', 3), ('majority vote (two or more models)', 2), ('any model', 1)):
        group = [x for x, v in votes.items() if v >= low]
        tp = correct(group)
        p, r, f = prf(tp, len(group) - tp, expected - tp)
        summary.append((f'score when a pair counts if: {name}', f'precision {p:.3f}, recall {r:.3f}, F1 {f:.3f}'))

    # books: only those answered by all three models can be compared
    full = [i for i in gt if all(given[m][i] is not None for m in models)]
    kind = {}
    for i in full:
        a = [frozenset(given[m][i]) for m in models]
        same = Counter(a).most_common(1)[0]
        kind[i] = (('all three same, no in-file prequel' if not same[0] else 'all three same prequels') if same[1] == 3 else
                   'two models same' if same[1] == 2 else 'no agreement')
    summary += [('BOOKS (full in-file answer of the book)', ''), ('books answered by all three models', pct(len(full), len(gt)))]
    for k in ('all three same prequels', 'all three same, no in-file prequel', 'two models same', 'no agreement'):
        group = [i for i in full if kind[i] == k]
        summary.append((k, pct(len(group), len(full))))
        if k.startswith('all'):
            summary.append(('  of these fully correct', pct(sum(given[models[0]][i] == truth[i] for i in group), len(group))))
    everyone_none = [i for i in full if all(i in said_none[m] for m in models)]
    summary.append(('all three answered "none" (no EXTERNAL book either)', pct(len(everyone_none), len(full))))
    summary.append(('  of these correct', pct(sum(not truth[i] for i in everyone_none), len(everyone_none))))

    summary.append(('MODEL BY MODEL', ''))
    for a, b in combinations(models, 2):
        pa, pb = ({(i, p) for i, ps in given[m].items() for p in ps or ()} for m in (a, b))
        both = [i for i in gt if given[a][i] is not None and given[b][i] is not None]
        summary += [(f'{a} and {b}: pairs given by both, of pairs given by either', pct(len(pa & pb), len(pa | pb))),
                    (f'{a} and {b}: books with the same answer', pct(sum(given[a][i] == given[b][i] for i in both), len(both)))]

    with open(os.path.join(out_dir, 'agreement_pairs.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'title', 'prequel_item_id', 'prequel_title', *models, 'models_agreeing', 'in_ground_truth'])
        order = {i: n for n, i in enumerate(gt)}
        for i, p in sorted(votes, key=lambda x: (order[x[0]], order[x[1]])):
            w.writerow([i, gt[i]['title'], p, gt[p]['title'], *('yes' if p in (given[m][i] or ()) else 'no' for m in models),
                        votes[i, p], 'yes' if p in truth[i] else 'no'])
    with open(os.path.join(out_dir, 'agreement_books.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['item_id', 'title', 'book_type', 'ground_truth', *models, 'agreement'])
        show = lambda s: 'NO ANSWER' if s is None else ';'.join(sorted(s, key=int)) or 'none'
        for i, g in gt.items():
            w.writerow([i, g['title'], g['book_type'], show(truth[i]), *(show(given[m][i]) for m in models),
                        kind.get(i, 'not compared: a model gave no answer')])
    with open(os.path.join(out_dir, 'agreement_summary.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([('measure', 'value'), *summary])
    for k, v in summary:
        print(f'{k}: {v}' if v != '' else k)
    return dict(summary)


if __name__ == '__main__':
    main()
