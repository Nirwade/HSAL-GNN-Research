#!/usr/bin/env python3
# Builds the case study document (.docx and .html; the .pdf is printed from the .html) in the format of the 300-book one.
# Numbers come from the CSVs in results/, page styles from the 300-book .docx.
#   python3 make_doc.py
import csv
import html
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict

from extract_prequels import PROMPT
from score_prequels import authors, model_pairs, prf, truth_pairs

csv.field_size_limit(sys.maxsize)
D = os.path.expanduser('~/Downloads/')
TEMPLATE = D + 'case_study_2/HSAL_Case_Study_Prequel_Detection_300_Books.docx'
RAW = D + 'Goodreads_Fantasy_Raw.csv'
OUT = '../case_study_3/HSAL_Case_Study_Prequel_Detection_Fantasy_100k'
MODELS = [('llama3.1_8b', 'Llama 3.1 8B'), ('mistral', 'Mistral 7B'), ('gemma2_9b', 'Gemma 2 9B')]
IDS, NAMES = [m for m, _ in MODELS], [n for _, n in MODELS]
DRIVE = {  # files in the public Drive folder of the study
    'candidates': '18WlMKr9dTY6mUEW-P2DNBW9jACtc4EXG', 'ground_truth': '17rrDlUMQuGgahFGIS29APE31IXl86wew',
    'llm': ['1cePoJFH2pREVcj-ItPWwZvDPHWmdBCrZ', '1IBJMS2d7EGP0Frx3SpOJg7w34Mupvus4', '1k05L3B47nqOZsQevJ2Ex3rSOtwnH__t5'],
    'scored': ['1_Oea7FVGWC3AZpLE6AuDpD13KFWUJ4db', '10Fa983hC1AdY4Mp6Hwwpcv9RjtmIk3SD', '1YgKETJ1yAmqTzwJL7-KmH3mw_sfKQGNo'],
    'pairs': '1hY0wHYWob9f-wxv5L3j2nKotE1nZwaGT', 'books': '1f-x975CM8bUmHMPacp3W0NQzusrp1zFR', 'summary': '1fJ8NjdTn5MIMb2bmfoxTFGNvvtm93U1f'}
read = lambda p: list(csv.DictReader(open(p, encoding='utf-8')))
num = lambda n: f'{n:,}'
pct = lambda a, b: f'{num(a)} (under 0.1%)' if 0 < a / b < .0005 else f'{num(a)} ({a / b:.1%})'

# ---------- numbers ----------
gt = {r['item_id']: r for r in read('ground_truth_100k.csv')}
truth = {i: truth_pairs(r) for i, r in gt.items()}
scored = {m: read(f'results/scored_prequels_100k_{m}.csv') for m in IDS}
given = {m: model_pairs(read(f'results/llm_prequels_100k_{m}.csv')) for m in IDS}
summary = {m: {r['measure']: r['value'] for r in read(f'results/scored_prequels_100k_{m}_summary.csv')} for m in IDS}
report = {m: {r[0].strip(): int(r[1].replace(',', '')) for r in list(csv.reader(open(f'results/match_report_{m}.csv')))[1:]} for m in IDS}
agree = [r for r in csv.reader(open('results/agreement_summary.csv'))][1:]
ag = {}
for k, v in agree:                       # "of these correct" lines belong to the line above
    ag[(last + ' | correct') if k.startswith('  ') else k] = v
    last = last if k.startswith('  ') else k
commas = lambda s: re.sub(r'\d{4,}', lambda x: num(int(x.group())), str(s)).replace('/', ' of ')
row = lambda label, key: [label, *(commas(summary[m][key]) for m in IDS)]
TYPES = ['series book with prequels', 'first series book in file', 'standalone']
kinds = {t: [i for i in gt if gt[i]['book_type'] == t] for t in TYPES}

wrong, outcome, holder = {}, {}, {}
for m in IDS:
    w, rows = Counter(), defaultdict(set)
    near = 0
    for r in scored[m]:
        rows[r['item_id']].add(r['result'])
        if r['result'].startswith('wrong'):
            a, b = gt[r['item_id']], gt[r['prequel_item_id']]
            if a['series'] and a['series'] == b['series'] and float(b['series_number']) > float(a['series_number']):
                w['later'] += 1
            elif authors(a['author']) & authors(b['author']):
                w['same author'] += 1
                x, y = set(a['series'].split()), set(b['series'].split())
                near += bool(x and y and (x <= y or y <= x))
            else:
                w['other'] += 1
    wrong[m], holder[m] = w, near
    c = Counter()
    for i in kinds[TYPES[0]]:
        s = rows[i]
        c['no answer' if 'no answer' in s else 'right' if 'correct' in s else
          'none' if any(x.startswith('none') for x in s) else 'other'] += 1
    outcome[m] = c

ratings = {}
with open(RAW, encoding='utf-8') as f:
    for r in csv.DictReader(f):
        if r['book_id'] in gt:
            ratings.setdefault(r['book_id'], int(r['ratings_count'] or 0))
popular = []
for name, lo, hi in (('Under 1,000', 0, 1e3), ('1,000 to 9,999', 1e3, 1e4), ('10,000 to 99,999', 1e4, 1e5), ('100,000 or more', 1e5, 1e12)):
    ids = [i for i in kinds[TYPES[0]] if lo <= ratings[i] < hi]
    n = sum(len(truth[i]) for i in ids)
    popular.append([name, num(len(ids)), num(n), *(f'{sum(len(truth[i] & (given[m][i] or set())) for i in ids) / n:.3f}' for m in IDS)])
votes = Counter((i, p) for m in IDS for i, ps in given[m].items() for p in ps or ())
def vote(low):
    g = [x for x, v in votes.items() if v >= low]
    tp = sum(p in truth[i] for i, p in g)
    return [num(len(g)), num(tp), *(f'{x:.3f}' for x in prf(tp, len(g) - tp, 17940 - tp))]
none_ok = len(kinds[TYPES[1]]) + len(kinds[TYPES[2]])
PLACE = re.compile(r'^(unknown|untitled|not (available|specified|known)|book (\d+|one|two|three)\b)', re.I)
place = {m: sum(r['prequel_item_id'] == 'EXTERNAL' and bool(PLACE.match(r['named_title'].strip())) for r in scored[m]) for m in IDS}
def high(m, result):
    c = [r['confidence'] for r in scored[m] if r['result'].startswith(result)]
    return c.count('high') / len(c)
vol = [i for i in kinds[TYPES[0]] if re.search(r'\bvol', gt[i]['title'].split('(')[0], re.I)]
def recall(ids, m):
    return sum(len(truth[i] & (given[m][i] or set())) for i in ids) / sum(len(truth[i]) for i in ids)
not_vol = sorted(set(kinds[TYPES[0]]) - set(vol))

def answer(i, m=None):
    s = truth[i] if m is None else given[m][i]
    if s is None:
        return 'no answer'
    if not s and m and any(r['prequel_item_id'] == 'EXTERNAL' for r in by_item[m][i]):
        return 'none in the file'
    return '; '.join(gt[p]['title'].replace('  ', ' ') for p in sorted(s, key=lambda p: (gt[p]['series'], int(gt[p]['series_number'] or 0)))) or 'none'
by_item = {m: defaultdict(list) for m in IDS}
for m in IDS:
    for r in scored[m]:
        by_item[m][r['item_id']].append(r)
EXAMPLES = ['17332218', '13497', '1', '41865', '28547', '29217027', '594574', '15420']
gt_title = lambda i: gt[i]['title'].replace('  ', ' ')

# ---------- text ----------
doc = []
H = lambda t: doc.append(('h2', t))
P = lambda t='': doc.append(('p', t))
BOLD = lambda t: doc.append(('b', t))
LINK = lambda i: doc.append(('link', f'https://drive.google.com/file/d/{i}/view?usp=sharing'))
UL = lambda *items: doc.extend(('li', t) for t in items)
T = lambda head, rows, widths: doc.append(('table', [head, *rows], widths))
W4 = [3360, 2000, 2000, 2000]

doc += [('h1', 'HSAL Case Study: Prequel Detection on Fantasy 100k'),
        ('b', 'HSAL Case Study: Fantasy and Paranormal (Title, Description and Author), three local LLMs')]
P()
P('Dataset: Goodreads Fantasy and Paranormal 100k (Goodreads_fantasy_paranormal_HSAL_100k.csv, 100,000 interactions, 56,129 users, 23,900 '
  'distinct books). "100k" is the number of interactions, not of books. 20,040 of the books are in this test. Descriptions are cut to 500 characters.')
P()
H('1. What was done')
UL('The 300-book case study is repeated on the Fantasy 100k dataset, with three LLMs that run locally: Llama 3.1 8B, Mistral 7B and Gemma 2 9B.',
   'Each prompt has one book and no candidate list. The LLM names the prequels it knows from memory.',
   'Code matches the named titles to item_ids of the file, scores them against the ground truth and compares the three models.',
   'In the 300-book study Claude saw all 300 books in one prompt and could pick prequels from the list. Here the models have no list, so the two sets of scores are not directly comparable.')
BOLD('Steps')
UL('build_data.py: candidate file and ground truth from the dataset and the Goodreads records.',
   'extract_prequels.py and run_extract.sbatch: one prompt per book, for each model, on the UB CCR cluster.',
   'match_titles.py: named titles to item_ids.',
   'score_prequels.py: score of each model against the ground truth.',
   'compare_models.py: agreement between the three models.',
   'test_scripts.py: checks all of the above on made-up books with known answers. All checks passed before the run.')
P()
H('2. Data')
UL('Dataset: 23,900 distinct books. 20,040 are used: 19,594 main numbered series books and 446 standalone books.',
   'Each row has item_id, title, author and description, all taken from that book\'s own Goodreads record. 555 books have no description (NOT AVAILABLE).',
   'Only main numbered books are used (#1, #2, #3). Left out: 1,011 novellas (such as #1.5) or #0 books, 387 omnibus editions (such as #1-4), 30 second '
   'editions of the same number, and 2,432 series books with no series number in the title, because their correct answer is not known.',
   'The series name and number are removed from the titles, so the LLM cannot read the order from the title. For example "Pale Demon (The Hollows, #9)" '
   'is given as "Pale Demon". Manga titles keep their own "Vol." number, which is part of the title.')
BOLD('Candidate list (input to the LLMs)')
LINK(DRIVE['candidates'])
P()
H('3. Ground truth')
UL('A book\'s prequels are every earlier book of the same series that is also in the file (all earlier books).',
   'Same series means the same series name in the Goodreads title and a shared author.',
   '9,447 books have prequels in the file (17,940 prequel pairs). 10,593 have none: 10,147 that are the first book of their series in the file and 446 standalones.',
   'The first book of a series in the file is not always #1. If the LLM names a real earlier book that is not in the file, it is marked EXTERNAL and is not an error.',
   'The ground truth is used for evaluation only. It is never shown to the LLMs and is not used when titles are matched.')
BOLD('Ground truth')
LINK(DRIVE['ground_truth'])
P()
H('4. Prompt')
P('The same prompt is used for all books and all three models. The parts in { } are filled in for each book.')
P()
doc += [('pre', l) for l in PROMPT.replace('{{', '{').replace('}}', '}').split('\n')]
P()
H('5. Output format')
UL('One CSV file per model, one row per (book, prequel) pair: item_id | prequel_item_id | prequel_title | relationship_type | evidence | source | confidence. Extra columns: the title and author as the LLM wrote them, and how they were matched.',
   'Prequel in the file: prequel_item_id is its item_id.',
   'Prequel not in the file: prequel_item_id is EXTERNAL, with title and author.',
   'No prequel: one row with prequel_item_id none. Every one of the 20,040 item_ids is in each file.',
   'DROPPED marks a title that is the book itself or was named twice. NO ANSWER marks a book without a usable answer. Neither is scored as a pair.')
BOLD('Models and run')
T(['', *NAMES], [['Ollama name', 'llama3.1:8b', 'mistral', 'gemma2:9b'], ['Jobs (about 5,010 books each)', '4', '4', '4'],
                 ['Time per job', '1 h 20 min to 2 h 26 min', '1 h 12 min to 1 h 19 min', '2 h 16 min to 2 h 25 min'],
                 ['Books without a usable answer', *(summary[m]['books without a usable answer (parse failures)'] for m in IDS)]], W4)
UL('Run on 13 December 2026 on UB CCR (faculty cluster, scavenger partition) with Ollama 0.34.4, one GPU per job (V100, A40, A100 or H100) and 8 books at a time. The model was fully on the GPU in all 12 jobs.',
   'Temperature 0. The answer is forced into a fixed JSON form, with the reasoning written before has_prequel.',
   'An answer that could not be read was asked again (temperature 0.2), up to 3 times, and all failed books got a second round of tries. A book that still failed is counted as wrong in "books fully correct", and its prequels as missed.',
   'All failures have one cause: the model went on listing titles until it reached the length limit.')
BOLD('How a named title is matched to an item_id')
UL('A shared author is always needed. If the title is the book itself, it is dropped.',
   'Exact: same title after removing capitals, punctuation, accents and a leading "The" or "A".',
   'Near: title similarity of 0.9 or more, with the same numbers in both titles.',
   'Anything else is EXTERNAL.',
   'Check of the matcher: when it is given the 17,940 correct titles as they are in the file, it finds 17,920 (99.9%).')
labels = [('Titles named', 'titles named'), ('Matched, exact title', 'exact'), ('Matched, near title', 'near'), ('EXTERNAL', 'not matched (EXTERNAL)'),
          ('Dropped: the book itself', 'self'), ('Dropped: named twice', 'repeated')]
T(['Titles', *NAMES], [[l, *(num(report[m][k]) for m in IDS)] for l, k in labels], W4)
P()
BOLD('LLM results')
for n, i in zip(NAMES, DRIVE['llm']):
    P(n)
    LINK(i)
P()
BOLD('Scored results (every LLM row marked correct, wrong, missed or external)')
for n, i in zip(NAMES, DRIVE['scored']):
    P(n)
    LINK(i)
P()
H('6. Results')
T(['Measure', *NAMES], [
    ['Books answered', *(f'{num(sum(v is not None for v in given[m].values()))} of 20,040 ({sum(v is not None for v in given[m].values()) / 20040:.2%})' for m in IDS)], row('Prequel pairs in ground truth', 'prequel pairs expected (ground truth)'),
    row('Prequel pairs given by the LLM (in the file)', 'in-file pairs given by the model'), row('Correct pairs', 'correct pairs'),
    row('Wrong pairs', 'wrong pairs'), row('Missed pairs', 'missed pairs'), row('Precision', 'precision'), row('Recall', 'recall'), row('F1', 'F1'),
    row('Books fully correct', 'books fully correct')], W4)
P()
T(['Book type (books)', *NAMES], [
    row(f'{label} ({num(len(kinds[t]))})', f'fully correct: {t}') for t, label in
    zip(TYPES, ('Series books with prequels', 'First series book in the file (answer none)', 'Standalone (answer none)'))], W4)
UL(f'Fully correct means that the in-file prequels are exactly those of the ground truth. {num(none_ok)} of the 20,040 books ({none_ok / 20040:.1%}) have the answer none, so a '
   'model that always answers none would already get that share right. "Books fully correct" is only about 2 points above this, so precision and recall say more about the models.',
   'At least one correct prequel was found for ' + ', '.join(f'{commas(summary[m]["series books with at least one correct prequel"])} series books ({n})' for m, n in MODELS) + '.')
P()
BOLD('Recall by how well known the book is (number of Goodreads ratings)')
T(['Ratings of the book', 'Books', 'Pairs', *NAMES], popular, [2160, 1200, 1200, 1600, 1600, 1600])
P()
BOLD('Agreement between the three models')
P('Compared on item_id and prequel_item_id, for prequels in the file.')
split = lambda k: commas(ag[k])
T(['Pair given by', 'Pairs', 'Of these correct'], [
    [label, split(k), split(k + ' | correct')] for label, k in (('All three models', 'given by all three models'), ('Exactly two', 'given by exactly two'), ('Only one', 'given by only one'))],
  [3120, 3120, 3120])
P()
T(['A pair counts if given by', 'Pairs', 'Correct', 'Precision', 'Recall', 'F1'],
  [['all three', *vote(3)], ['two or more (majority vote)', *vote(2)], ['any model', *vote(1)]], [3060, 1260, 1260, 1260, 1260, 1260])
P()
T(['Full answer of the book (in the file)', 'Books', 'Of these fully correct'], [
    ['All three name the same prequels', split('all three same prequels'), split('all three same prequels | correct')],
    ['All three name no prequel in the file', split('all three same, no in-file prequel'), split('all three same, no in-file prequel | correct')],
    ['Two models the same', split('two models same'), 'not counted'], ['No agreement', split('no agreement'), 'not counted']], [3120, 3120, 3120])
pair = lambda a, b, k: commas(ag[f'{a} and {b}: {k}'])
P()
T(['Two models', 'Pairs given by both, of pairs given by either', 'Books with the same answer'], [
    [f'{na} and {nb}', pair(a, b, 'pairs given by both, of pairs given by either'), pair(a, b, 'books with the same answer')]
    for (a, na), (b, nb) in ((MODELS[0], MODELS[1]), (MODELS[0], MODELS[2]), (MODELS[1], MODELS[2]))], [3120, 3120, 3120])
k = 'all three answered "none" (no EXTERNAL book either)'
UL('36 books are not compared, because at least one model gave no usable answer.',
   f'All three models name no prequel at all, also no EXTERNAL one, for {split(k)} books. For {split(k + " | correct")} of these, none is correct.',
   f'{split("ground-truth pairs found by no model")} ground truth pairs were found by no model.')
BOLD('Agreement results')
for n, i in (('Every pair, which models gave it, correct or not', 'pairs'), ('One row per book', 'books'), ('Summary', 'summary')):
    P(n)
    LINK(DRIVE[i])
P()
H('7. Errors')
BOLD('Series books with prequels: what the model did')
T(['Books', *NAMES], [[label, *(pct(outcome[m][key], 9447) for m in IDS)] for label, key in (
    ('At least one correct prequel', 'right'), ('Only wrong or EXTERNAL titles', 'other'), ('No prequel named', 'none'), ('No usable answer', 'no answer'))], W4)
P()
BOLD('Wrong pairs: which book was named instead')
T(['Wrong pairs', *NAMES], [[label, *(pct(wrong[m][key], sum(wrong[m].values())) for m in IDS)] for label, key in (
    ('Same author, another series or standalone', 'same author'), ('A later book of the same series', 'later'), ('Another author', 'other'))], W4)
P()
BOLD('Examples')
T(['Book (ground truth title)', 'Ground truth prequels', *(f'{n} (in the file)' for n in NAMES)],
  [[gt_title(i), answer(i), *(answer(i, m) for m in IDS)] for i in EXAMPLES], [1700, 1915, 1915, 1915, 1915])
UL('"None in the file" means that the model named only EXTERNAL titles, or only the book itself.',
   'Iron Gold (Red Rising Saga, #4) follows the three Red Rising books, so all three models are right about the story. The ground truth has two series names, "Red Rising" and "Red Rising Saga", and counts the pairs as wrong. '
   'In ' + ', '.join(f'{holder[m]} of the {num(sum(wrong[m].values()))} wrong pairs ({n})' for m, n in MODELS) + ' the two books have the same author and one series name is part of the other. Some of these are right in the same way, others are not.',
   'Dragonsinger and Dragonflight are both set on Pern, but in different series (Harper Hall and Dragonriders of Pern). The pair counts as wrong under the same-series rule.',
   'A title without its subtitle stays EXTERNAL, and so does a title that differs between countries ("Philosopher\'s Stone" and "Sorcerer\'s Stone"). Accepting titles that differ only in the subtitle would add at most 276 correct pairs for Llama, 85 for Mistral and 200 for Gemma, and recall would be 0.212, 0.169 and 0.153.')
P()
H('8. Prequels outside the candidate list')
E_ = [('EXTERNAL titles named', 'EXTERNAL books named'), ('Earlier book of the same series in Goodreads', 'external: earlier book of the same series in Goodreads'),
      ('Real book of this author, not shown as earlier in this series', 'external: real book in Goodreads, not shown as earlier in this series'),
      ('Not found in Goodreads under this title and author', 'external: not found in Goodreads')]
ext = lambda m, k: int(summary[m][k])
T(['EXTERNAL titles', *NAMES], [[l, *((num if n == 0 else lambda v, m=m: pct(v, ext(m, E_[0][1])))(ext(m, k)) for m in IDS)] for n, (l, k) in enumerate(E_)], W4)
UL('These titles are not part of the score. They were looked up in the Goodreads index of the project.',
   f'Between {min(ext(m, E_[3][1]) / ext(m, E_[0][1]) for m in IDS):.0%} and {max(ext(m, E_[3][1]) / ext(m, E_[0][1]) for m in IDS):.0%} were not found. Some are real books with another spelling or title, but many are made up: the author is right and the title does not exist.',
   f'Llama also wrote placeholders such as "Book 1" or "Unknown" in {num(place["llama3.1_8b"])} rows (Mistral {place["mistral"]}, Gemma {place["gemma2_9b"]}).')
P()
H('9. Observations')
v2, v3 = vote(2), vote(3)
P_ = lambda m, k: summary[m][k]
UL(f'Llama 3.1 8B has the best recall ({P_("llama3.1_8b", "recall")}) and F1 ({P_("llama3.1_8b", "F1")}). Mistral has the best precision ({P_("mistral", "precision")}). Gemma 2 9B is the largest of the three and has the lowest recall ({P_("gemma2_9b", "recall")}).',
   'All three miss at least 80% of the prequel pairs, and about half of the in-file pairs they give are wrong. From memory alone, with one book per prompt, these models are not good enough to build prequel edges for the whole dataset.',
   f'Well-known books are answered far better. For books with 100,000 or more ratings recall is {popular[3][3]} (Llama), {popular[3][4]} (Mistral) and {popular[3][5]} (Gemma). For books with under 1,000 ratings it is {popular[0][3]}, {popular[0][4]} and {popular[0][5]}, and these are {len([i for i in kinds[TYPES[0]] if ratings[i] < 1000]) / 9447:.0%} of the series books with prequels.',
   'The models seldom say that they do not know. When they do not know a series, they usually name books by the right author that do not exist or belong to another series, although the prompt says not to invent titles.',
   f'Books with a "Vol." number in the title, mostly manga, are much easier, because the number shows which volumes come before. Recall for these {len(vol)} books is ' + ', '.join(f'{recall(vol, m):.3f} ({n})' for m, n in MODELS) + '. For all other series books it is ' + ', '.join(f'{recall(not_vol, m):.3f}' for m in IDS) + '.',
   'The confidence given by the models does not separate right from wrong. It is high for ' + ', '.join(f'{high(m, "correct"):.0%} of the correct and {high(m, "wrong"):.0%} of the wrong pairs ({n})' for m, n in MODELS) + '.',
   f'Agreement helps more. A pair given by all three models is correct {float(v3[2]):.1%} of the time, a pair given by only one model {ag["given by only one | correct"].split("(")[1][:-1]}. The price is recall: {v3[3]} when all three must agree, {v2[3]} with a majority vote. The F1 of the majority vote ({v2[4]}) is not better than Llama alone.',
   f'Some answers contradict themselves. Gemma said has_prequel true without naming a title for {num(report["gemma2_9b"]["has_prequel true but no title"])} books (Mistral {report["mistral"]["has_prequel true but no title"]}, Llama {report["llama3.1_8b"]["has_prequel true but no title"]}). These are counted as no prequel named. For A Feast for Crows, Mistral names the earlier books in its reasoning and then answers has_prequel false.',
   'The ground truth depends on the series names in Goodreads. Where one story runs under two series names, a true earlier book is counted as wrong, so the true precision is somewhat higher than shown.')

text = ' '.join(str(x) for x in doc)
assert not re.search('[–—‘’“”]', re.sub(r"\('table'.*?\]\)", '', text)), 'dash or curly quote in the text'

# ---------- docx ----------
X = lambda t: html.escape(t, quote=True)
def run(t, bold=False, font='Arial'):
    b = '<w:b w:val="1"/><w:bCs w:val="1"/>' if bold else ''
    return f'<w:r><w:rPr><w:rFonts w:ascii="{font}" w:cs="{font}" w:eastAsia="{font}" w:hAnsi="{font}"/>{b}<w:color w:val="000000"/></w:rPr><w:t xml:space="preserve">{X(t)}</w:t></w:r>'
para = lambda t, ppr='', **k: f'<w:p><w:pPr>{ppr}</w:pPr>{run(t, **k) if t else ""}</w:p>'
def table(rows, widths):
    side = ''.join(f'<w:{s} w:color="000000" w:space="0" w:sz="6" w:val="single"/>' for s in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'))
    out = f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="left"/><w:tblBorders>{side}</w:tblBorders><w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="60" w:type="dxa"/><w:right w:w="60" w:type="dxa"/></w:tblCellMar><w:tblLook w:val="0600"/></w:tblPr><w:tblGrid>'
    out += ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths) + '</w:tblGrid>'
    for n, r in enumerate(rows):
        assert len(r) == len(widths), r
        out += '<w:tr><w:trPr><w:cantSplit w:val="1"/>' + ('<w:tblHeader w:val="1"/>' if n == 0 else '') + '</w:trPr>'
        out += ''.join(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="top"/></w:tcPr>{para(c, bold=n == 0)}</w:tc>' for c, w in zip(r, widths)) + '</w:tr>'
    return out + '</w:tbl>'
rels = []
def link(url):
    rels.append(f'<Relationship Id="rIdL{len(rels)}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{X(url)}" TargetMode="External"/>')
    r = run(url, bold=True).replace('<w:color w:val="000000"/>', '<w:color w:val="1155cc"/><w:u w:val="single"/>')
    return f'<w:p><w:hyperlink r:id="rIdL{len(rels) - 1}">{r}</w:hyperlink></w:p>'
body = ''
for kind, t, *more in doc:
    body += {'h1': lambda: para(t, '<w:pStyle w:val="Heading1"/>', bold=True),
             'h2': lambda: para(t, '<w:pStyle w:val="Heading2"/><w:keepNext/>', bold=True),
             'b': lambda: para(t, '<w:keepNext/>', bold=True), 'p': lambda: para(t), 'link': lambda: link(t), 'pre': lambda: para(t, font='Roboto'),
             'li': lambda: para(t, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:ind w:left="600" w:hanging="360"/>'),
             'table': lambda: table(t, more[0])}[kind]()
with zipfile.ZipFile(TEMPLATE) as src, zipfile.ZipFile(OUT + '.docx', 'w', zipfile.ZIP_DEFLATED) as dst:
    for name in src.namelist():
        data = src.read(name)
        if name == 'word/document.xml':
            old = data.decode('utf-8')
            data = (old[:old.index('<w:body>') + 8] + body + old[old.rindex('<w:sectPr'):]).encode('utf-8')
        elif name == 'word/_rels/document.xml.rels':        # the links of the 300-book document
            data = re.sub(r'<Relationship [^>]*TargetMode="External"/>', '', data.decode('utf-8')).replace('</Relationships>', ''.join(rels) + '</Relationships>').encode('utf-8')
        dst.writestr(name, data)

# ---------- html, printed to pdf ----------
h, in_list = '', False
for kind, t, *more in doc:
    if (kind == 'li') != in_list:
        h += '<ul>' if kind == 'li' else '</ul>'
        in_list = kind == 'li'
    if kind == 'link':
        h += f'<p class="b"><a href="{X(t)}">{X(t)}</a></p>'
    elif kind == 'table':
        total = sum(more[0])
        h += '<table><colgroup>' + ''.join(f'<col style="width:{w / total:.2%}">' for w in more[0]) + '</colgroup>'
        for n, r in enumerate(t):
            h += ('<thead>' if n == 0 else '') + '<tr>' + ''.join(f'<{"th" if n == 0 else "td"}>{X(c)}</{"th" if n == 0 else "td"}>' for c in r) + '</tr>' + ('</thead>' if n == 0 else '')
        h += '</table>'
    else:
        tag, cls = {'h1': ('h1', ''), 'h2': ('h2', ''), 'b': ('p', ' class="b"'), 'p': ('p', ''), 'pre': ('p', ' class="pre"'), 'li': ('li', '')}[kind]
        h += f'<{tag}{cls}>{X(t) or "&nbsp;"}</{tag}>'
h += '</ul>' if in_list else ''
open(OUT + '.html', 'w', encoding='utf-8').write(f'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>HSAL Case Study: Prequel Detection on Fantasy 100k</title><style>
@page {{ size: Letter; margin: 1in }} body {{ font: 11pt/1.2 Arial, sans-serif; color: #000; background: #fff; max-width: 6.5in; margin: 0 auto }}
h1 {{ font-size: 24pt; margin: 12pt 0 }} h2 {{ font-size: 18pt; margin: 6pt 0 10pt; break-after: avoid }} p {{ margin: 0 }} .b {{ font-weight: bold; break-after: avoid; margin-top: 4pt }} .b a {{ color: #1155cc }} .pre {{ font-family: Roboto, Arial, sans-serif; white-space: pre-wrap }}
ul {{ margin: 4pt 0 6pt; padding-left: 30pt }} table {{ border-collapse: collapse; width: calc(100% - 2px); margin-left: 1px; table-layout: fixed; margin-top: 4pt; margin-bottom: 4pt }}
th, td {{ border: .75pt solid #000; text-align: left; vertical-align: top; padding: 1pt 3pt; overflow-wrap: break-word; font-weight: normal }} th {{ font-weight: bold }} tr {{ break-inside: avoid }}
</style></head><body>{h}</body></html>''')
print('written', OUT, '| wrong near-series', holder, '| placeholders', place)
