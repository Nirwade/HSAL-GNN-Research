#!/usr/bin/env python3
# Asks one local LLM (through Ollama) for the prequels of every book in candidates_100k.csv, one book per prompt, from
# the model's own memory. No candidate list and no ground truth is shown. Standard library only (CCR nodes lack requests).
#   python3 extract_prequels.py --model gemma2:9b --parts 4 --part 0
# One JSON line per call is added to answers/<model>_part<N>.jsonl. A restart skips the books already answered;
# failed calls are written with status "fail:..." and are asked again, so they never count as done.
import argparse
import csv
import http.client
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434/api/chat')
TIMEOUT = 300
MAX_TOKENS = 2048      # enough for about 45 prequels, the longest answer in the data; stops endless lists
TRIES = 3              # calls per book in one pass
PASSES = 2             # a second pass over the failed books at the end
STOP_AFTER = 40        # this many lost connections in a row = the server is gone, stop so the job can restart

PROMPT = """You are an expert on fantasy and paranormal books. Below is ONE book.

item_id: {item_id}
Title: {title}
Author: {author}
Description: {description}
[If the description is "NOT AVAILABLE": no synopsis exists. Judge only from the title and author. Do not invent plot content.]

TASK: Name ALL the PREQUELS of this book that you know of. Use the text above and your own knowledge of this book, its author and its series.
A prequel of this book is any book in the same series that comes before it in series order: ALL earlier books, not only the one immediately before.

RULES:
- Think first, then answer: say which series the book belongs to, which number it has in that series, and which books come before it.
- Give every earlier book as its own entry, with its exact title and its author. Do not write ranges such as "Books 1-5".
- For manga and other numbered volumes, give every earlier volume as its own entry, with its volume number in the title.
- List only main books of the series: no novellas, short stories, box sets or omnibus editions.
- Never list the book itself, and never list later books of the series.
- If the book is the first of its series, or is not part of a series, or you do not know any earlier book, the answer is has_prequel false with an empty list. This is a normal and correct answer.
- Do not invent titles. Leave out any book you are not sure exists.

Respond with ONLY a JSON object with these fields, in this order:
{{
  "series": "series name, or empty string if none or unknown",
  "reasoning": "2 or 3 short sentences: the series, the place of this book in it, and which books come before it, or why there are none",
  "source": "TEXT" (from the description above) or "MEMORY" (your own knowledge) or "BOTH",
  "confidence": "high" or "medium" or "low",
  "has_prequel": true or false,
  "prequels": [{{"title": "exact title", "author": "author name"}}]
}}"""

SCHEMA = {   # Ollama keeps this field order, so the reasoning is always written before has_prequel
    'type': 'object',
    'properties': {
        'series': {'type': 'string'},
        'reasoning': {'type': 'string'},
        'source': {'type': 'string', 'enum': ['TEXT', 'MEMORY', 'BOTH']},
        'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']},
        'has_prequel': {'type': 'boolean'},
        'prequels': {'type': 'array', 'items': {
            'type': 'object', 'properties': {'title': {'type': 'string'}, 'author': {'type': 'string'}},
            'required': ['title', 'author']}},
    },
    'required': ['series', 'reasoning', 'source', 'confidence', 'has_prequel', 'prequels'],
}


def check(answer):
    """The answer as a dict with clean types, or ValueError when a needed field is missing or has the wrong type."""
    if not isinstance(answer, dict) or not isinstance(answer.get('has_prequel'), bool) or not isinstance(answer.get('prequels'), list):
        raise ValueError('wrong fields')
    prequels = []
    for p in answer['prequels']:
        if not isinstance(p, dict):
            raise ValueError('wrong prequel entry')
        if str(p.get('title') or '').strip():
            prequels.append({'title': str(p['title']).strip(), 'author': str(p.get('author') or '').strip()})
    return {**{k: str(answer.get(k) or '').strip() for k in ('series', 'reasoning', 'source', 'confidence')},
            'has_prequel': answer['has_prequel'], 'prequels': prequels}


def ask(model, book):
    """One book: up to TRIES calls. The first is at temperature 0; a retry needs some randomness to give another answer."""
    start, raw, status = time.time(), '', ''
    for attempt in range(TRIES):
        body = {'model': model, 'messages': [{'role': 'user', 'content': PROMPT.format(**book)}], 'format': SCHEMA,
                'stream': False, 'keep_alive': -1,
                'options': {'temperature': 0.2 if attempt else 0, 'seed': attempt, 'num_predict': MAX_TOKENS}}
        try:
            req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                reply = json.loads(resp.read().decode())
            raw = reply['message']['content']
            if reply.get('done_reason') == 'length':
                status = 'fail:cut off'
                continue
            return {'item_id': book['item_id'], 'status': 'ok', 'attempts': attempt + 1, **check(json.loads(raw)),
                    'seconds': round(time.time() - start, 2)}
        except (OSError, http.client.HTTPException) as e:   # timeouts and refused connections
            status = f'fail:connection {type(e).__name__}'
            time.sleep(2)
        except (ValueError, KeyError) as e:                 # not JSON, or the fields are wrong
            status = f'fail:bad answer {type(e).__name__}'
    return {'item_id': book['item_id'], 'status': status, 'attempts': TRIES, 'raw': raw, 'seconds': round(time.time() - start, 2)}


def read_answers(path):
    """The answers in one file. A line cut in half by a stopped job is skipped."""
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--books', default='candidates_100k.csv')
    ap.add_argument('--out_dir', default='answers')
    ap.add_argument('--workers', type=int, default=8, help='keep equal to OLLAMA_NUM_PARALLEL')
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--part', type=int, default=0)
    a = ap.parse_args()

    with open(a.books, encoding='utf-8') as f:
        books = [b for n, b in enumerate(csv.DictReader(f)) if n % a.parts == a.part]   # fixed, a restart keeps the same books
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{a.model.replace(':', '_')}_part{a.part}of{a.parts}.jsonl")
    if os.path.exists(path):
        with open(path, 'rb+') as f:   # finish a half written last line, so the next answer starts on its own line
            if f.seek(0, 2) and f.seek(-1, 2) is not None and f.read(1) != b'\n':
                f.write(b'\n')

    for n_pass in range(PASSES):
        done = {r['item_id'] for r in read_answers(path) if r['status'] == 'ok'}
        todo = [b for b in books if b['item_id'] not in done]
        print(f'[{a.model}] part {a.part} of {a.parts}, pass {n_pass + 1}: {len(books):,} books, {len(done):,} done, {len(todo):,} to do', flush=True)
        if not todo:
            break
        start, yes, fail, lost = time.time(), 0, 0, 0
        with open(path, 'a', encoding='utf-8') as out, ThreadPoolExecutor(a.workers) as pool:
            for n, r in enumerate(pool.map(lambda b: ask(a.model, b), todo), 1):
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
                out.flush()
                yes += r.get('has_prequel', False)
                fail += r['status'] != 'ok'
                lost = lost + 1 if r['status'].startswith('fail:connection') else 0
                if lost >= STOP_AFTER:
                    pool.shutdown(wait=False, cancel_futures=True)
                    print('the Ollama server does not answer any more, stopping', flush=True)
                    sys.exit(3)
                if n % 50 == 0 or n == len(todo):
                    each = (time.time() - start) / n
                    print(f'  {n:,}/{len(todo):,} yes={yes} no={n - yes - fail} fail={fail} {each:.2f}s/book '
                          f'left={(len(todo) - n) * each / 60:.0f}min', flush=True)
    done = {r['item_id'] for r in read_answers(path) if r['status'] == 'ok'}
    print(f'finished: {len(done):,} of {len(books):,} books answered, {len(books) - len(done)} still failed')


if __name__ == '__main__':
    main()
