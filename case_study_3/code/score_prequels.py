#!/usr/bin/env python3
# Scores the result CSV of one model against ground_truth_100k.csv, with the measures of the 300-book study.
#   python3 score_prequels.py llama3.1_8b   ->  results/scored_prequels_100k_<model>.csv  and  ..._summary.csv
# In-file pairs: correct (in the ground truth), wrong (not in it), missed (in it, not given by the model).
# Fully correct book: its in-file prequels are exactly those of the ground truth. A book without an answer is never correct.
# EXTERNAL books are outside the score. They are only looked up in the full Goodreads index: is it a real book by that
# author, and is it an earlier book of the same series?
import csv
import gzip
import os
import re
import sys
from collections import Counter, defaultdict

from match_titles import TAG, authors, norm_title

csv.field_size_limit(sys.maxsize)
INDEX = os.path.expanduser('~/Downloads/HSAL-LLM-Edges/goodreads_full_index.csv.gz')
SERIES = re.compile(r'\(([^()#]+?),?\s*#\s*(\d+(?:\.\d+)?)[^()]*\)\s*$')
TYPES = ['series book with prequels', 'first series book in file', 'standalone']
NOT_PAIRS = {'none', 'EXTERNAL', 'DROPPED', 'NO ANSWER'}


def truth_pairs(r):
    return set() if r['gt_prequel_item_ids'] == 'none' else set(r['gt_prequel_item_ids'].split(';'))


def model_pairs(rows):
    """item_id -> set of in-file prequel item_ids; None when the model gave no answer for the book."""
    pairs = {}
    for r in rows:
        if r['prequel_item_id'] == 'NO ANSWER':
            pairs[r['item_id']] = None
        else:
            pairs.setdefault(r['item_id'], set()).update({r['prequel_item_id']} - NOT_PAIRS)
    return pairs


def prf(tp, fp, fn):
    p, r = tp / (tp + fp) if tp + fp else 0, tp / (tp + fn) if tp + fn else 0
    return p, r, 2 * p * r / (p + r) if p + r else 0


def series_key(name):
    return re.sub(r'^the | series$', '', norm_title(name))


def check_external(rows, gt, index_path):
    """Adds 'external: ...' results to the EXTERNAL rows."""
    wanted, found = defaultdict(list), {}
    for n, r in enumerate(rows):
        if r['prequel_item_id'] == 'EXTERNAL':
            for form in {norm_title(r['named_title']), norm_title(TAG.sub('', r['named_title']))} - {''}:
                wanted[form].append(n)
    with gzip.open(index_path, 'rt', encoding='utf-8') as f:
        for b in csv.DictReader(f):
            for n in wanted.get(norm_title(TAG.sub('', b['title'])), ()):
                r, g = rows[n], gt[rows[n]['item_id']]
                if not authors(b['authors']) & (authors(r['named_author']) or authors(g['author'])):
                    continue
                m = SERIES.search(b['title'])
                earlier = bool(m and g['series'] and series_key(m.group(1)) == series_key(g['series'])
                               and float(m.group(2)) < float(g['series_number']))
                found[n] = found.get(n, False) or earlier
    for n, r in enumerate(rows):
        if r['prequel_item_id'] == 'EXTERNAL':
            r['result'] = ('external: earlier book of the same series in Goodreads' if found.get(n) else
                           'external: real book in Goodreads, not shown as earlier in this series' if n in found else
                           'external: not found in Goodreads')


def main(model, gt_csv='ground_truth_100k.csv', out_dir='results', index_path=INDEX):
    gt = {r['item_id']: r for r in csv.DictReader(open(gt_csv, encoding='utf-8'))}
    rows = list(csv.DictReader(open(os.path.join(out_dir, f'llm_prequels_100k_{model}.csv'), encoding='utf-8')))
    given = model_pairs(rows)
    assert set(given) == set(gt), 'the result CSV does not cover the books of the ground truth'
    truth = {i: truth_pairs(r) for i, r in gt.items()}
    for r in rows:
        p, g = r['prequel_item_id'], truth[r['item_id']]
        if p not in NOT_PAIRS:
            r['result'] = 'correct' if p in g else 'wrong: not a prequel in ground truth'
        elif p == 'none':
            r['result'] = 'none (wrong: book has in-file prequels)' if g else 'none (correct)'
        elif p in ('DROPPED', 'NO ANSWER'):
            r['result'] = {'DROPPED': 'not scored: ' + r['match'], 'NO ANSWER': 'no answer'}[p]
    check_external(rows, gt, index_path)

    by_book = defaultdict(list)
    for r in rows:
        by_book[r['item_id']].append(r)
    out = []
    for i, g in gt.items():
        missed = [{'item_id': i, 'prequel_item_id': p, 'prequel_title': gt[p]['title'], 'relationship_type': 'Prequel',
                   'result': 'missed (in ground truth, not given by the model)'} for p in sorted(truth[i] - (given[i] or set()), key=int)]
        out += [{**r, 'title': g['title'], 'ground_truth_prequels': g['gt_prequel_titles']} for r in by_book[i] + missed]
    with open(os.path.join(out_dir, f'scored_prequels_100k_{model}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, restval='', fieldnames=['item_id', 'title', 'prequel_item_id', 'prequel_title', 'relationship_type', 'evidence',
                           'source', 'confidence', 'named_title', 'named_author', 'match', 'ground_truth_prequels', 'result'])
        w.writeheader()
        w.writerows(out)

    tp = sum(len(truth[i] & (p or set())) for i, p in given.items())
    fp = sum(len((p or set()) - truth[i]) for i, p in given.items())
    fn = sum(len(truth[i] - (p or set())) for i, p in given.items())
    p, r, f1 = prf(tp, fp, fn)
    right = {i for i in gt if given[i] == truth[i]}
    of = lambda n, total: f'{n}/{total} ({n / total:.1%})' if total else '0/0'
    types = {t: [i for i in gt if gt[i]['book_type'] == t] for t in TYPES}
    ext = Counter(x['result'] for x in rows if x['prequel_item_id'] == 'EXTERNAL')
    some = [i for i in types[TYPES[0]] if given[i] and given[i] & truth[i]]
    summary = [
        ('books answered', of(sum(v is not None for v in given.values()), len(gt))),
        ('books without a usable answer (parse failures)', sum(v is None for v in given.values())),
        ('prequel pairs expected (ground truth)', tp + fn), ('in-file pairs given by the model', tp + fp),
        ('correct pairs', tp), ('wrong pairs', fp), ('missed pairs', fn),
        ('precision', f'{p:.3f}'), ('recall', f'{r:.3f}'), ('F1', f'{f1:.3f}'),
        ('books fully correct', of(len(right), len(gt))),
        *((f'fully correct: {t}', of(len(right & set(b)), len(b))) for t, b in types.items()),
        ('series books with at least one correct prequel', of(len(some), len(types[TYPES[0]]))),
        *((f'wrong pairs: {t}', sum(len((given[i] or set()) - truth[i]) for i in b)) for t, b in types.items()),
        ('books where the model itself answered none', sum(x['prequel_item_id'] == 'none' for x in rows)),
        ('EXTERNAL books named', sum(ext.values())), *sorted(ext.items()),
        ('book named as its own prequel (not scored)', sum(x['match'] == 'self' for x in rows)),
    ]
    with open(os.path.join(out_dir, f'scored_prequels_100k_{model}_summary.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([('measure', 'value'), *summary])
    print(model)
    for k, v in summary:
        print(f'  {k}: {v}')
    return dict(summary)


if __name__ == '__main__':
    for m in sys.argv[1:] or ['llama3.1_8b', 'mistral', 'gemma2_9b']:
        main(m)
