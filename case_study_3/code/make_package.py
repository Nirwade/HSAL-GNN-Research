#!/usr/bin/env python3
# Puts the CSVs of the study in ../case_study_3 with the file names and column order of the 300-book folder (case_study_2).
#   python3 make_package.py      (make_doc.py writes the document there)
import csv
import shutil
import sys

csv.field_size_limit(sys.maxsize)
OUT = '../case_study_3/'
MODELS = {'llama3.1_8b': 'llama', 'mistral': 'mistral', 'gemma2_9b': 'gemma'}
LLM = ['item_id', 'prequel_item_id', 'prequel_title', 'relationship_type', 'evidence', 'source', 'confidence']      # as before
SCORED = ['item_id', 'title', *LLM[1:], 'ground_truth_prequels', 'result']                                          # as before
EXTRA = ['named_title', 'named_author', 'match']                                                                    # new, at the end

for name in ('candidates_100k.csv', 'ground_truth_100k.csv'):
    shutil.copy(name, OUT + name)
for name in ('pairs', 'books', 'summary'):
    shutil.copy(f'results/agreement_{name}.csv', f'{OUT}agreement_100k_{name}.csv')
for model, short in MODELS.items():
    for kind, fields in (('llm', LLM + EXTRA), ('scored', SCORED + EXTRA)):
        with open(f'results/{kind}_prequels_100k_{model}.csv', encoding='utf-8') as f, \
             open(f'{OUT}{kind}_prequels_100k_results_{short}.csv', 'w', newline='', encoding='utf-8') as g:
            rows = csv.DictReader(f)
            assert set(rows.fieldnames) == set(fields), set(rows.fieldnames) ^ set(fields)
            w = csv.DictWriter(g, fields)
            w.writeheader()
            w.writerows(rows)
