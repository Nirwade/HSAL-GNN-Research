#!/usr/bin/env python3
# Turns the answers of one model (answers/<model>_part*.jsonl) into the result CSV of the case study: the titles the
# model named are matched by code to item_ids of candidates_100k.csv. The ground truth is not read here.
#   python3 match_titles.py llama3.1_8b      ->  results/llm_prequels_100k_llama3.1_8b.csv  and  results/match_report_<model>.csv
# Matching rules, in this order; a shared author is always needed:
#   1. self: the named title is the book itself, so it is dropped (reported, never matched)
#   2. exact: same normalized title
#   3. near: title similarity of 0.9 or more and the same numbers in both titles
#   otherwise the named book is EXTERNAL (not in the file)
import csv
import glob
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from extract_prequels import read_answers

NEAR = 0.9
TAG = re.compile(r'\s*\((?:[^()]|\([^()]*\))*\)\s*$')
WORDS = {w: str(n) for n, w in enumerate('one two three four five six seven eight nine ten eleven twelve'.split(), 1)}
WORDS |= {w: str(n) for n, w in enumerate('ii iii iv v vi vii viii ix x'.split(), 2)}
FIELDS = ['item_id', 'prequel_item_id', 'prequel_title', 'relationship_type', 'evidence', 'source', 'confidence',
          'named_title', 'named_author', 'match']


def plain(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', text.lower()) if not unicodedata.combining(c))
    return ' '.join(re.sub(r'[^\w\s]', ' ', re.sub(r"['’‘`]", '', text.replace('&', ' and '))).replace('_', ' ').split())


def norm_title(title):
    words = [str(int(w)) if w.isdecimal() else w for w in plain(title).split()]          # Vol. 01 = Vol. 1
    words = ['vol' if w == 'volume' else w for w in words]
    return ' '.join(words[1:] if len(words) > 1 and words[0] in ('the', 'a', 'an') else words)


def numbers(normalized):
    return sorted(WORDS.get(w, w) for w in normalized.split() if w in WORDS or any(c.isdigit() for c in w))


def authors(text):
    """Each author as (all letters joined, last name + first initial): 'J. K. Rowling' = 'J.K. Rowling' = 'JK Rowling'."""
    keys = set()
    for name in re.split(r'[;,/&]|\band\b|\bwith\b', text):
        words = plain(name).split()
        if words:
            keys.add(''.join(words))
            if len(words) > 1:
                keys.add((words[-1], words[0][0]))
    return keys


class Matcher:
    def __init__(self, books):
        self.title = {b['item_id']: norm_title(b['title']) for b in books}
        self.authors = {b['item_id']: authors(b['author']) for b in books}
        self.raw_author = {b['item_id']: b['author'] for b in books}
        self.by_author, self.by_title = defaultdict(set), defaultdict(set)
        for i, keys in self.authors.items():
            self.by_title[self.title[i]].add(i)
            for k in keys:
                self.by_author[k].add(i)

    def match(self, item, named_title, named_author):
        """(item_id or None, how). An answer without an author is taken to mean the author of the asked book."""
        title = named_title
        by = re.match(r'(.+)\s+(?:by|/)\s+(.+)$', title)          # "Dead Witch Walking by Kim Harrison", only if it is the author
        named = authors(named_author) or authors(self.raw_author[item])
        if by and authors(by.group(2)) & (named | self.authors[item]):
            title = by.group(1)
        same_author = set().union(*(self.by_author[k] for k in named if k in self.by_author))
        forms = [f for f in dict.fromkeys([norm_title(title), norm_title(TAG.sub('', title))]) if f]   # with and without "(Series, #1)"
        if not forms:
            return None, 'external'
        if named & self.authors[item] and self.title[item] in forms:
            return None, 'self'
        for form in forms:
            found = (self.by_title.get(form, set()) & same_author) - {item}
            if len(found) == 1:
                return found.pop(), 'exact'
            if found:
                return None, 'ambiguous'                          # same title and author twice in the file
        best = max(((SequenceMatcher(None, form, self.title[i]).ratio(), i == item, i) for form in forms for i in same_author
                    if numbers(form) == numbers(self.title[i])), default=(0, False, None))
        if best[0] >= NEAR:
            return (None, 'self') if best[1] else (best[2], 'near')
        # still EXTERNAL; the reason is only kept for the report
        if any(self.by_title.get(form) for form in forms):
            return None, 'external: title is in the file with another author'
        if any(len(min(form, t, key=len).split()) >= 2 and (form.startswith(t + ' ') or t.startswith(form + ' '))
               for form in forms for i in same_author if i != item for t in [self.title[i]]):
            return None, 'external: only the subtitle differs from a book in the file'
        return None, 'external'


def result_rows(book, answer, matcher, titles):
    """The rows of one book in the format of the 300-book study."""
    base = {'item_id': book['item_id']}
    if answer is None:
        return [{**base, 'prequel_item_id': 'NO ANSWER', 'prequel_title': '', 'relationship_type': '', 'match': 'failed call'}]
    base |= {'evidence': ' '.join(answer['reasoning'].split()), 'source': answer['source'], 'confidence': answer['confidence']}
    rows, seen = [], set()
    for p in answer['prequels'] if answer['has_prequel'] else []:
        found, how = matcher.match(book['item_id'], p['title'], p['author'])
        row = {**base, 'relationship_type': 'Prequel', 'named_title': p['title'], 'named_author': p['author'], 'match': how}
        key = found or norm_title(p['title'])
        if how == 'self' or key in seen:
            how = 'self' if how == 'self' else 'repeated'
            rows.append({**row, 'prequel_item_id': 'DROPPED', 'prequel_title': p['title'], 'relationship_type': '', 'match': how})
            continue
        seen.add(key)
        rows.append({**row, 'prequel_item_id': found or 'EXTERNAL',
                     'prequel_title': titles[found] if found else f"{p['title']} / {p['author']}"})
    if not seen:
        note = ('has_prequel true but no title' if answer['has_prequel'] and not answer['prequels'] else
                'has_prequel false but titles listed' if not answer['has_prequel'] and answer['prequels'] else '')
        rows.append({**base, 'prequel_item_id': 'none', 'prequel_title': 'none', 'relationship_type': 'none', 'match': note})
    return rows


def main(model, books_csv='candidates_100k.csv', answers_dir='answers', out_dir='results'):
    books = list(csv.DictReader(open(books_csv, encoding='utf-8')))
    titles = {b['item_id']: b['title'] for b in books}
    answers = {}
    for path in sorted(glob.glob(os.path.join(answers_dir, glob.escape(model) + '_part*.jsonl'))):
        for r in read_answers(path):
            if r['status'] == 'ok':
                answers.setdefault(r['item_id'], r)
    unknown = set(answers) - set(titles)
    assert not unknown, f'answers for books that are not in the file: {sorted(unknown)[:5]}'
    matcher = Matcher(books)
    rows = [row for b in books for row in result_rows(b, answers.get(b['item_id']), matcher, titles)]
    assert {r['item_id'] for r in rows} == set(titles)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'llm_prequels_100k_{model}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval='')
        w.writeheader()
        w.writerows(rows)
    how = Counter(r['match'] for r in rows if r.get('named_title'))
    named = sum(how.values())
    report = [('books in the file', len(books)), ('books answered', len(answers)), ('books without an answer', len(books) - len(answers)),
              ('titles named', named), ('matched to an item_id', how['exact'] + how['near']),
              ('not matched (EXTERNAL)', sum(r['prequel_item_id'] == 'EXTERNAL' for r in rows)), *sorted(('  ' + k, v) for k, v in how.items()),
              ('has_prequel true but no title', sum(r['match'] == 'has_prequel true but no title' for r in rows)),
              ('has_prequel false but titles listed', sum(r['match'] == 'has_prequel false but titles listed' for r in rows))]
    with open(os.path.join(out_dir, f'match_report_{model}.csv'), 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerows([('measure', 'value'), *report])
    print(model)
    for k, v in report:
        print(f'  {k}: {v:,}')


if __name__ == '__main__':
    for m in sys.argv[1:] or ['llama3.1_8b', 'mistral', 'gemma2_9b']:
        main(m)
