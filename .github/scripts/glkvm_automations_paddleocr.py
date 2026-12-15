#!/usr/bin/env python3
"""Keeps glkvm-automations/models in step with PaddlePaddle's models on Hugging Face.

For each model in glkvm-automations/models/manifest.json, the newest commit of its
Hugging Face repository is compared with the commit its copies came from, file by
file: the ONNX model by the SHA-256 in Hugging Face's file list, and inference.yml
(its pre- and post-processing and, for recognition, its character list) by its
content. Changed files are downloaded at that commit and checked against the SHA-256
and size listed; once all are, they replace the copies, and the manifest and the
README's table follow. Nothing is changed when a download fails or does not match.

Newer generations of a model (another repository, such as PP-OCRv6 for PP-OCRv5)
are reported once each and not downloaded: the userscript needs changes for them.

For the workflow, GITHUB_OUTPUT gets: changed (true or false) and message (the
commit message); update and update_file (the title and text of the issue opened for
an update, or nothing), done_file (the comment that marks it done once the copies are
committed, where {commit} stands for that commit); newer and newer_file (the issue
reporting newer generations, or nothing). GITHUB_STEP_SUMMARY gets the report.
"""

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

HF = 'https://huggingface.co'
USER_AGENT = 'glkvm-automations-models (+https://github.com/helloton/payload)'
FOLDER = 'glkvm-automations'
MANIFEST = f'{FOLDER}/models/manifest.json'
README = f'{FOLDER}/README.md'
TABLE_START = '<!-- models: written by .github/scripts/glkvm_automations_paddleocr.py -->'
TABLE_END = '<!-- /models -->'


class Problem(Exception):
    """Something that stops the update: nothing is changed."""


def request(url, tries=3, pause=10):
    """The answer to a GET, tried again after a network error or a server error."""
    for attempt in range(1, tries + 1):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': USER_AGENT}), timeout=120)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == tries:
                raise Problem(f'{url}: HTTP {error.code}') from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == tries:
                raise Problem(f'{url}: {error}') from error
        time.sleep(pause * attempt)
    raise AssertionError('unreachable')


def api(path):
    with request(f'{HF}/api/{path}') as answer:
        return json.load(answer)


def download(url, folder):
    """Downloads to a new file in `folder`: (its path, SHA-256, size)."""
    digest = hashlib.sha256()
    size = 0
    with request(url) as answer, tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
        while chunk := answer.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
            out.write(chunk)
    return out.name, digest.hexdigest(), size


class HuggingFace:
    """What the check needs from Hugging Face (replaced in the tests)."""

    def latest(self, repo):
        """The newest commit of a model repository, and its files: {path: {sha256 (LFS files only), size}}."""
        commit = api(f'models/{repo}')['sha']
        files = {}
        for entry in api(f'models/{repo}/tree/{commit}'):
            if entry.get('type') == 'file':
                files[entry['path']] = {'sha256': (entry.get('lfs') or {}).get('oid'), 'size': entry.get('size')}
        return commit, files

    def fetch(self, repo, commit, path, folder):
        return download(f'{HF}/{repo}/resolve/{commit}/{urllib.parse.quote(path)}', folder)

    def search(self, text):
        """PaddlePaddle's model repositories whose names contain `text`."""
        query = urllib.parse.urlencode({'author': 'PaddlePaddle', 'search': text, 'limit': 100})
        return [model['id'] for model in api(f'models?{query}')]


def check_model(hf, model, folder, download_all, downloads, notes):
    """
    Downloads what changed in one model's repository (into `downloads`, checked);
    returns (its newest commit, [(copy, its new file, sha256, size)] for the copies that change).
    """
    repo = model['repo']
    commit, upstream = hf.latest(repo)
    changes = []
    for copy in model['files']:
        source = upstream.get(copy['from'])
        if source is None:
            raise Problem(f'{repo}: no {copy["from"]} at {commit}')
        if source['sha256'] == copy['sha256'] and not download_all:
            continue  # an LFS file (the model) listed with the copy's SHA-256: the same file
        path, sha256, size = hf.fetch(repo, commit, copy['from'], folder)
        downloads.append(path)
        if (source['sha256'] and sha256 != source['sha256']) or size != source['size']:
            raise Problem(f'{repo}: {copy["from"]} at {commit} is not the file Hugging Face lists')
        if sha256 != copy['sha256']:
            changes.append((copy, path, sha256, size))
    if not changes and commit != model['revision']:
        notes.append(f'{model["name"]}: Hugging Face has a newer commit ({commit[:7]}), with the same files.')
    if any(copy['file'].endswith('.yml') for copy, *_ in changes):
        notes.append(
            f'{model["name"]}: its inference.yml changed. Check the pre- and post-processing'
            + (', and the character list,' if model['name'].startswith('th_') else '')
            + ' against the userscript before it uses this model.'
        )
    return commit, changes


def newer_generations(hf, manifest):
    """Repositories of newer generations not reported before."""
    found = set()
    for model in manifest['models']:
        newer = model['newer']
        for repo in hf.search(newer['search']):
            match = re.fullmatch(newer['pattern'], repo)
            if match and int(match.group(1)) > newer['generation']:
                found.add(repo)
    return sorted(found - set(manifest['newerSeen']))


def table(manifest):
    rows = [
        '| File | What it is | From (Hugging Face, at this revision) | Bytes | SHA-256 |',
        '| --- | --- | --- | --- | --- |',
    ]
    for model in manifest['models']:
        link = f'[{model["repo"]}]({HF}/{model["repo"]}/tree/{model["revision"]})'
        for copy in model['files']:
            if copy['file'].endswith('.onnx'):
                what = model['what']
            else:
                what = 'its pre- and post-processing' + (', and character list' if model['name'].startswith('th_') else '')
            rows.append(
                f'| `models/{copy["file"]}` | {what} | {link} `{copy["from"]}` | {copy["size"]:,} | `{copy["sha256"]}` |'
            )
    return '\n'.join(rows)


def write_readme(root, manifest):
    path = os.path.join(root, README)
    with open(path, encoding='utf-8') as file:
        text = file.read()
    start = text.index(TABLE_START) + len(TABLE_START)
    end = text.index(TABLE_END)
    with open(path, 'w', encoding='utf-8') as file:
        file.write(f'{text[:start]}\n\n{table(manifest)}\n\n{text[end:]}')


def run(root, hf, download_all=False):
    """Checks and updates; returns the report, and what the workflow commits and reports (see the top)."""
    with open(os.path.join(root, MANIFEST), encoding='utf-8') as file:
        manifest = json.load(file)
    folder = os.path.join(root, FOLDER, 'models')
    downloads = []
    notes = []
    updates = []
    try:
        checked = [(model, *check_model(hf, model, folder, download_all, downloads, notes)) for model in manifest['models']]
        newer = newer_generations(hf, manifest)
        for model, commit, changes in checked:  # every download is checked: now the copies change
            if not changes:
                continue
            for copy, path, sha256, size in changes:
                os.replace(path, os.path.join(folder, copy['file']))
                copy.update(sha256=sha256, size=size)
            names = ', '.join(copy['file'] for copy, *_ in changes)
            updates.append(f'{model["name"]}: {model["revision"][:7]} → {commit[:7]} on Hugging Face ({names})')
            model['revision'] = commit
    finally:
        for path in downloads:
            if os.path.exists(path):
                os.remove(path)
    manifest['newerSeen'] = sorted(set(manifest['newerSeen']) | set(newer))
    if updates or newer:
        with open(os.path.join(root, MANIFEST), 'w', encoding='utf-8') as file:
            file.write(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        write_readme(root, manifest)

    report = ['## PaddleOCR models for GLKVM Automations', '']
    if updates:
        report += ['Updated from Hugging Face:', ''] + [f'- {line}' for line in updates] + ['']
    else:
        report += ['Up to date with Hugging Face' + (', every file downloaded and checked.' if download_all else '.'), '']
    report += [f'- {note}' for note in notes] + ([''] if notes else [])
    newer_list = [f'- [{repo}]({HF}/{repo})' for repo in newer]
    if newer:
        report += ['Newer generations on Hugging Face, not downloaded (the userscript needs changes for them):', '']
        report += newer_list + ['']

    result = {'changed': bool(updates or newer), 'report': '\n'.join(report), 'message': ''}
    result.update(update='', update_body='', done='', newer='', newer_body='')
    if updates:
        result['message'] = '\n'.join([f'{FOLDER}: PaddleOCR models updated from Hugging Face', ''] + updates + notes)
        result['update'] = (
            f'{FOLDER}: PaddleOCR models updated (' + '; '.join(line.split(' on ')[0] for line in updates) + ')'
        )
        result['update_body'] = '\n'.join(
            ['Updated on Hugging Face:', '']
            + [f'- {line}' for line in updates]
            + [f'- {note}' for note in notes]
            + [
                '',
                'The new files have been downloaded and checked against their SHA-256. This issue is closed as done',
                f'once they are copied to `{FOLDER}/models`; it stays open if that does not finish.',
            ]
        )
        done = [
            f'Copied to `{FOLDER}/models` in {{commit}}.',
            '',
            'The userscript keeps loading the files it is pinned to. To use these, pin them in its `PADDLE`:',
            '',
        ]
        for model in manifest['models']:
            onnx = next(copy for copy in model['files'] if copy['file'].endswith('.onnx'))
            done += [
                f'- {model["name"]}: `sha256: \'{onnx["sha256"]}\'`',
                f'  - `{HF}/{model["repo"]}/resolve/{model["revision"]}/{onnx["from"]}`',
                f'  - `https://cdn.jsdelivr.net/gh/helloton/payload@{{commit}}/{FOLDER}/models/{onnx["file"]}`',
            ]
        result['done'] = '\n'.join(done)
    elif newer:
        result['message'] = f'{FOLDER}: newer PaddleOCR models on Hugging Face noted ({", ".join(newer)})'
    if newer:
        result['newer'] = (
            f'{FOLDER}: newer PaddleOCR models on Hugging Face (' + ', '.join(r.split('/')[1] for r in newer) + ')'
        )
        result['newer_body'] = '\n'.join(
            ['Newer generations of the models on Hugging Face:', '']
            + newer_list
            + [
                '',
                'They are not downloaded: the userscript needs changes for them (their files, settings and character',
                'list differ). This issue stays open until you decide.',
            ]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', default='.', help='the payload repository (default: here)')
    parser.add_argument('--download-all', action='store_true', help='download and check every file')
    args = parser.parse_args()
    try:
        result = run(args.root, HuggingFace(), args.download_all)
    except Problem as problem:
        print(f'::error::{problem}')
        return 1
    print(result['report'])
    folder = os.environ.get('RUNNER_TEMP') or tempfile.gettempdir()
    outputs = {'changed': 'true' if result['changed'] else 'false', 'update': result['update'], 'newer': result['newer']}
    for name in ('update_body', 'done', 'newer_body'):
        path = os.path.join(folder, f'glkvm-automations-{name.replace("_body", "")}.md')
        with open(path, 'w', encoding='utf-8') as file:
            file.write(result[name] + '\n')
        outputs[f'{name.replace("_body", "")}_file'] = path
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as file:
            file.write(result['report'] + '\n')
    if os.environ.get('GITHUB_OUTPUT'):
        delimiter = secrets.token_hex(16)
        with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as file:
            file.writelines(f'{name}={value}\n' for name, value in outputs.items())
            file.write(f'message<<{delimiter}\n{result["message"]}\n{delimiter}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
