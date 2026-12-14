#!/usr/bin/env python3
# Checks of the extraction, matching, scoring and agreement scripts on small made-up books and answers (no real model).
import csv
import gzip
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import compare_models
import match_titles
import score_prequels
from extract_prequels import read_answers

HERE = os.path.dirname(os.path.abspath(__file__))
BOOKS = [  # item_id, title, author, type, series, number, prequels
    ('1', 'The Red Gate', 'A.B. Stone', 'first series book in file', 'gates', 1, []),
    ('2', 'The Blue Gate', 'A.B. Stone; Ilu Strator', 'series book with prequels', 'gates', 2, ['1']),
    ('3', "The Keeper's Green Gate", 'A.B. Stone', 'series book with prequels', 'gates', 3, ['1', '2']),
    ('4', 'Moon Cat, Vol. 01', 'Yuki Mori', 'first series book in file', 'moon cat', 1, []),
    ('5', 'Moon Cat, Vol. 2', 'Yuki Mori', 'series book with prequels', 'moon cat', 2, ['4']),
    ('6', 'Moon Cat, Vol. 3: Night Song', 'Yuki Mori', 'series book with prequels', 'moon cat', 3, ['4', '5']),
    ('7', 'Alone', 'Solo Writer', 'standalone', '', '', []),
    ('8', 'Alone', 'Other Writer', 'standalone', '', '', []),
    ('9', 'Twin', 'Dup Author', 'standalone', '', '', []),
    ('10', 'Twin', 'Dup Author', 'standalone', '', '', []),
]


def setup(d):
    with open(f'{d}/books.csv', 'w', newline='') as f, open(f'{d}/gt.csv', 'w', newline='') as g:
        w, v = csv.writer(f), csv.writer(g)
        w.writerow(['item_id', 'title', 'author', 'description'])
        v.writerow(['item_id', 'title', 'author', 'book_type', 'series', 'series_number', 'gt_prequel_item_ids', 'gt_prequel_titles', 'gt_prequel_count'])
        for i, t, a, kind, s, n, pre in BOOKS:
            w.writerow([i, t, a, 'A story with {braces}.'])
            v.writerow([i, t, a, kind, s, n, ';'.join(pre) or 'none', 'x' if pre else 'none', len(pre)])
    with gzip.open(f'{d}/index.csv.gz', 'wt', newline='') as f:
        w = csv.writer(f)
        w.writerow(['book_id', 'title', 'authors', 'series_ids', 'series_names', 'ratings_count'])
        w.writerow([99, 'Gate Zero (Gates, #0.5)', 'A.B. Stone', '', '', 1])
        w.writerow([98, 'Other Work', 'A.B. Stone', '', '', 1])


def test_matcher():
    m = match_titles.Matcher([dict(zip(('item_id', 'title', 'author'), b)) for b in BOOKS])
    for item, title, author, want in [
        ('2', 'The Red Gate', 'A.B. Stone', ('1', 'exact')),
        ('2', 'Red Gate (Gates, #1)', 'A. B. Stone', ('1', 'exact')),          # article, series tag, spacing of initials
        ('2', 'The Red Gate by A.B. Stone', '', ('1', 'exact')),               # author inside the title, none given
        ('2', 'The Red Gate', 'Someone Else', (None, 'external: title is in the file with another author')),
        ('2', 'The Blue Gate', 'A.B. Stone', (None, 'self')),
        ('1', 'The Keepers Green Gates', 'AB Stone', ('3', 'near')),
        ('3', 'The Keeper’s Green Gate', 'A.B. Stone', (None, 'self')),
        ('6', 'Moon Cat, Volume 1', 'Yuki Mori', ('4', 'exact')),
        ('6', 'Moon Cat, Vol. 2', 'Yuki Mori', ('5', 'exact')),
        ('6', 'Moon Cat, Vol. 4', 'Yuki Mori', (None, 'external')),             # one digit away, must not match
        ('5', 'Moon Cat, Vol. 3', 'Yuki Mori', (None, 'external: only the subtitle differs from a book in the file')),
        ('7', 'Alone', 'Other Writer', ('8', 'exact')),
        ('7', 'Twin', 'Dup Author', (None, 'ambiguous')),
        ('9', 'Twin', 'Dup Author', (None, 'self')),
        ('2', '???', 'A.B. Stone', (None, 'external')),
    ]:
        got = m.match(item, title, author)
        assert got == want, (item, title, author, got, want)


def answer(i, *prequels, yes=None):
    return {'item_id': i, 'status': 'ok', 'reasoning': 'r', 'source': 'MEMORY', 'confidence': 'high',
            'has_prequel': bool(prequels) if yes is None else yes, 'prequels': [{'title': t, 'author': a} for t, a in prequels]}


def test_scores(d):
    S, Y = 'A.B. Stone', 'Yuki Mori'
    none = [answer(i) for i in ('7', '8', '9', '10')]
    models = {
        # correct 1->none, 2->1, 3->1 only (2 missed), 5->4, 6 wrong way; book 4 names a later volume (wrong); 7 has no answer
        'a': [answer('1', ('Gate Zero', S), ('Other Work', S), ('Made Up', S)), answer('2', ('The Red Gate', S), ('The Red Gate', S), ('The Blue Gate', S)),
              answer('3', ('The Red Gate', S)), answer('4', ('Moon Cat, Vol. 2', Y)), answer('5', ('Moon Cat, Vol. 1', Y)), answer('6'),
              {'item_id': '7', 'status': 'fail:cut off', 'raw': ''}, answer('8', yes=True), answer('9', ('Twin x', 'D'), yes=False), answer('10')],
        'b': [answer('1'), answer('2', ('The Red Gate', S)), answer('3', ('The Red Gate', S), ('The Blue Gate', S)), answer('4'),
              answer('5', ('Moon Cat, Vol. 1', Y)), answer('6', ('Moon Cat, Vol. 1', Y), ('Moon Cat, Vol. 2', Y))] + none,
        'c': [answer('1'), answer('2', ('The Red Gate', S)), answer('3'), answer('4', ('Moon Cat, Vol. 2', Y)), answer('5'),
              answer('6', ('Moon Cat, Vol. 1', Y))] + none,
    }
    os.makedirs(f'{d}/answers')
    for m, rows in models.items():
        with open(f'{d}/answers/{m}_part0of1.jsonl', 'w') as f:
            f.write('\n'.join(map(json.dumps, rows)) + '\n{"item_id": "1", "sta')   # last line cut by a stopped job
        match_titles.main(m, f'{d}/books.csv', f'{d}/answers', f'{d}/results')
    s = {m: score_prequels.main(m, f'{d}/gt.csv', f'{d}/results', f'{d}/index.csv.gz') for m in models}
    a = s['a']
    assert (a['prequel pairs expected (ground truth)'], a['in-file pairs given by the model'], a['correct pairs'], a['wrong pairs'], a['missed pairs']) == (6, 4, 3, 1, 3)
    assert (a['precision'], a['recall'], a['F1']) == ('0.750', '0.500', '0.600')
    assert a['books without a usable answer (parse failures)'] == 1
    assert a['books fully correct'] == '6/10 (60.0%)'            # 1, 2, 5, 8, 9, 10
    assert a['fully correct: standalone'] == '3/4 (75.0%)' and a['fully correct: first series book in file'] == '1/2 (50.0%)'
    assert a['wrong pairs: first series book in file'] == 1 and a['book named as its own prequel (not scored)'] == 1
    assert a['EXTERNAL books named'] == 3 and a['external: earlier book of the same series in Goodreads'] == 1
    assert a['external: real book in Goodreads, not shown as earlier in this series'] == 1 and a['external: not found in Goodreads'] == 1
    assert s['b']['F1'] == '1.000' and s['b']['books fully correct'] == '10/10 (100.0%)'
    c = compare_models.main(list(models), f'{d}/gt.csv', f'{d}/results')
    # pairs: 2-1 abc; 3-1 ab; 3-2 b; 4-5 ac (wrong); 5-4 ab; 6-4 bc; 6-5 b
    assert c['different pairs given by at least one model'] == 7
    assert c['given by all three models'] == '1/7 (14.3%)' and c['given by exactly two'] == '4/7 (57.1%)' and c['given by only one'] == '2/7 (28.6%)'
    assert c['score when a pair counts if: majority vote (two or more models)'] == 'precision 0.800, recall 0.667, F1 0.727'
    assert c['books answered by all three models'] == '9/10 (90.0%)'
    assert c['all three same prequels'] == '1/9 (11.1%)' and c['all three same, no in-file prequel'] == '4/9 (44.4%)'   # 1, 8, 9, 10
    assert c['two models same'] == '2/9 (22.2%)' and c['no agreement'] == '2/9 (22.2%)'                                  # 4, 5 / 3, 6
    assert c['all three answered "none" (no EXTERNAL book either)'] == '3/9 (33.3%)'
    assert c['a and b: pairs given by both, of pairs given by either'] == '3/7 (42.9%)'


def test_extraction(d):
    """The real extraction script against a fake Ollama server that fails in different ways."""
    calls = {}

    class Fake(BaseHTTPRequestHandler):
        def do_POST(self):
            prompt = json.loads(self.rfile.read(int(self.headers['Content-Length'])))['messages'][0]['content']
            i = prompt.split('item_id: ')[1].split('\n')[0]
            calls[i] = calls.get(i, 0) + 1
            good = json.dumps({'series': 's', 'reasoning': 'r', 'source': 'MEMORY', 'confidence': 'low', 'has_prequel': False, 'prequels': []})
            content, reason = good, 'stop'
            if i == '2' and calls[i] == 1:
                content = '{"broken'                       # one bad answer, then good
            if i == '3' and calls[i] <= 4:
                content, reason = good[:20], 'length'      # fails the whole first pass, good in the second
            if i == '5' and not state['fixed']:
                content = '{"has_prequel": "maybe"}'       # never good in the first run
            data = json.dumps({'message': {'content': content}, 'done_reason': reason}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    state = {'fixed': False}
    server = ThreadingHTTPServer(('127.0.0.1', 0), Fake)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    cmd = [sys.executable, f'{HERE}/extract_prequels.py', '--model', 'fake:1', '--books', f'{d}/books.csv', '--out_dir', f'{d}/out', '--workers', '3']
    env = {**os.environ, 'OLLAMA_URL': f'http://127.0.0.1:{server.server_port}/api/chat'}
    path = f'{d}/out/fake_1_part0of1.jsonl'
    subprocess.run(cmd, env=env, check=True)
    ok = [r['item_id'] for r in read_answers(path) if r['status'] == 'ok']
    assert sorted(ok, key=int) == [b[0] for b in BOOKS if b[0] != '5'], ok     # 5 failed and is not done
    assert calls['1'] == 1 and calls['2'] == 2 and calls['3'] == 5 and calls['5'] == 6, calls
    with open(path, 'a') as f:
        f.write('{"item_id": "5", "status": "ok"')                               # cut line
    state['fixed'] = True
    before = dict(calls)
    subprocess.run(cmd, env=env, check=True)                                      # restart: only book 5 is asked
    assert {i for i in calls if calls[i] != before[i]} == {'5'}
    ok = [r['item_id'] for r in read_answers(path) if r['status'] == 'ok']
    assert len(ok) == len(set(ok)) == 10
    for p in (0, 1, 2):                                                           # the parts cover every book once
        subprocess.run(cmd + ['--parts', '3', '--part', str(p)], env=env, check=True, stdout=subprocess.DEVNULL)
    parts = [r['item_id'] for p in (0, 1, 2) for r in read_answers(f'{d}/out/fake_1_part{p}of3.jsonl')]
    assert sorted(parts, key=int) == [b[0] for b in BOOKS]


with tempfile.TemporaryDirectory() as d:
    setup(d)
    test_matcher()
    test_scores(d)
    test_extraction(d)
print('ALL CHECKS PASSED')
