#!/usr/bin/env python3
# Candidate file and ground truth for the prequel case study on the Fantasy 100k dataset.
#   books: every distinct book of Goodreads_fantasy_paranormal_HSAL_100k.csv that is a main numbered series book
#   (#1, #2, #3) or a standalone; novellas (#1.5), omnibus editions (#1-4) and books whose series number is unknown
#   are left out; one book per number in a series (the most rated edition), as in the 300-book study
#   same series = same series name in the Goodreads title and a shared author
#   prequels = every earlier book of the series in the file
# The models only ever see candidates_100k.csv. Titles there have the series part removed.
import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict

csv.field_size_limit(sys.maxsize)
D = '/Users/shashi/Downloads/'
DATASET = D + 'HSAL-LLM-Edges/Data/Goodreads_fantasy_paranormal_HSAL_100k.csv'
AUTHORS = D + 'HSAL-LLM-Edges/Goodreads_Fantasy100k_books.csv'
RAW = D + 'Goodreads_Fantasy_Raw.csv'
SERIES = re.compile(r'\(([^()#]+?),?\s*#\s*(\d+(?:\.\d+)?)[\d.]*(\s*[-&,]\s*[\d.]+)?[^()]*\)\s*$')
TAG = re.compile(r'\s*\((?:[^()]|\([^()]*\))*#(?:[^()]|\([^()]*\))*\)')


def norm(text):
    text = unicodedata.normalize('NFKD', text.lower())
    return ' '.join(re.sub(r'[^\w\s]', ' ', ''.join(c for c in text if not unicodedata.combining(c))).split())


def author_names(authors):
    return {norm(a) for a in authors.split(';') if norm(a)}


hsal = {}
with open(DATASET, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        hsal[r['item_id']] = r['item_series_id']
authors = {r['item_id']: r['authors'] for r in csv.DictReader(open(AUTHORS, encoding='utf-8'))}
meta = {}
with open(RAW, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['book_id'] in hsal and r['book_id'] not in meta:
            meta[r['book_id']] = (r['title'].strip(), ' '.join(r['description'].split())[:500], int(r['ratings_count'] or 0))
assert len(meta) == len(hsal) == len(authors)

left_out, standalone, by_name = Counter(), [], defaultdict(list)
for i, (title, _, _) in meta.items():
    m = SERIES.search(title)
    if m is None:
        if not hsal[i].startswith('Series_') and '#' not in title:
            standalone.append(i)
        else:
            left_out['series number not in title'] += 1
    elif m.group(3):
        left_out['omnibus'] += 1
    elif float(m.group(2)) != int(float(m.group(2))) or float(m.group(2)) < 1:
        left_out['novella or #0'] += 1
    else:
        by_name[re.sub(r'^the | series$', '', norm(m.group(1)))].append((int(float(m.group(2))), i))

# split each series name into groups of books connected by a shared author
groups = []
for name, books in by_name.items():
    parts = []
    for pos, i in books:
        names, joined = author_names(authors[i]), [(pos, i)]
        keep = []
        for part_names, part in parts:
            if part_names & names:
                names |= part_names
                joined += part
            else:
                keep.append((part_names, part))
        parts = keep + [(names, joined)]
    groups += [(name, part) for _, part in parts]

rows = []
for name, part in groups:
    best = {}
    for pos, i in part:
        if pos not in best or meta[i][2] > meta[best[pos]][2]:
            best[pos] = i
    left_out['second edition of the same number'] += len(part) - len(best)
    order = sorted(best.items())
    for n, (pos, i) in enumerate(order):
        earlier = [b for _, b in order[:n]]
        rows.append((i, 'series book with prequels' if earlier else 'first series book in file', name, pos, earlier))
rows += [(i, 'standalone', '', '', []) for i in standalone]
rows.sort(key=lambda r: int(r[0]))

with open('candidates_100k.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['item_id', 'title', 'author', 'description'])
    for i, *_ in rows:
        w.writerow([i, TAG.sub('', meta[i][0]).strip(), authors[i], meta[i][1] or 'NOT AVAILABLE'])
with open('ground_truth_100k.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['item_id', 'title', 'author', 'book_type', 'series', 'series_number', 'gt_prequel_item_ids',
                'gt_prequel_titles', 'gt_prequel_count'])
    for i, kind, name, pos, earlier in rows:
        w.writerow([i, meta[i][0], authors[i], kind, name, pos, ';'.join(earlier) or 'none',
                    ' | '.join(meta[b][0] for b in earlier) or 'none', len(earlier)])
print(f'books in the 100k file {len(hsal):,}; in the test {len(rows):,}; left out {dict(left_out)}')
print('types', dict(Counter(r[1] for r in rows)), '| prequel pairs', sum(len(r[4]) for r in rows))
