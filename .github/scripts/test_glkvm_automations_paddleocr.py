"""Tests of glkvm_automations_paddleocr.py, with a fake Hugging Face (no network)."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import glkvm_automations_paddleocr as update  # noqa: E402

DET = 'PaddlePaddle/PP-OCRv5_mobile_det_onnx'
REC = 'PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx'
OLD_DET, OLD_REC = 'd' * 40, 'r' * 40
FILES = {  # the copies, as Hugging Face serves them at OLD_DET and OLD_REC
    DET: {'inference.onnx': b'det model v1', 'inference.yml': b'det settings v1'},
    REC: {'inference.onnx': b'rec model v1', 'inference.yml': b'rec settings and characters v1'},
}
COPIES = {DET: 'PP-OCRv5_mobile_det', REC: 'th_PP-OCRv5_mobile_rec'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class FakeHuggingFace:
    """Repositories at a commit; `served` overrides what a download gives (a bad copy)."""

    def __init__(self, repos=None, models=()):
        self.repos = repos or {DET: (OLD_DET, dict(FILES[DET])), REC: (OLD_REC, dict(FILES[REC]))}
        self.models = list(models)
        self.served = {}
        self.fetched = []

    def latest(self, repo):
        commit, files = self.repos[repo]
        listing = {path: {'sha256': sha(data) if path.endswith('.onnx') else None, 'size': len(data)} for path, data in files.items()}
        return commit, listing

    def fetch(self, repo, commit, path, folder):
        self.fetched.append((repo, commit, path))
        data = self.served.get((repo, path), self.repos[repo][1][path])
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            out.write(data)
        return out.name, sha(data), len(data)

    def search(self, text):
        return [repo for repo in self.models if text in repo]


class Payload:
    """A payload repository with the copies at OLD_DET and OLD_REC."""

    def __init__(self):
        self.root = tempfile.mkdtemp()
        models = os.path.join(self.root, update.FOLDER, 'models')
        os.makedirs(models)
        manifest = {'models': [], 'newerSeen': ['PaddlePaddle/PP-OCRv6_small_det_onnx']}
        for repo, commit, what in ((DET, OLD_DET, 'text detection'), (REC, OLD_REC, 'text recognition, Thai')):
            name = COPIES[repo]
            files = []
            for source, ext in (('inference.onnx', 'onnx'), ('inference.yml', 'yml')):
                data = FILES[repo][source]
                with open(os.path.join(models, f'{name}.{ext}'), 'wb') as file:
                    file.write(data)
                files.append({'file': f'{name}.{ext}', 'from': source, 'sha256': sha(data), 'size': len(data)})
            kind = 'det' if repo == DET else 'rec'
            prefix = '' if repo == DET else 'th_'
            manifest['models'].append(
                {
                    'name': name,
                    'what': what,
                    'repo': repo,
                    'revision': commit,
                    'files': files,
                    'newer': {
                        'search': f'_{kind}_onnx' if repo == DET else 'th_PP-OCRv',
                        'pattern': f'PaddlePaddle/{prefix}PP-OCRv(\\d+)_[a-z]+_{kind}_onnx',
                        'generation': 5,
                    },
                }
            )
        self.write('models/manifest.json', json.dumps(manifest, indent=2) + '\n')
        self.write('README.md', f'# Models\n\n{update.TABLE_START}\n{update.TABLE_END}\n\nMore.\n')

    def write(self, name, text):
        with open(os.path.join(self.root, update.FOLDER, name), 'w', encoding='utf-8') as file:
            file.write(text)

    def read(self, name, mode='r'):
        with open(os.path.join(self.root, update.FOLDER, name), mode) as file:
            return file.read()

    def manifest(self):
        return json.loads(self.read('models/manifest.json'))

    def leftovers(self):
        """Files in models/ other than the copies and the manifest (downloads not cleaned up)."""
        keep = {f'{name}.{ext}' for name in COPIES.values() for ext in ('onnx', 'yml')} | {'manifest.json'}
        return sorted(set(os.listdir(os.path.join(self.root, update.FOLDER, 'models'))) - keep)

    def close(self):
        shutil.rmtree(self.root)


class UpdateTest(unittest.TestCase):
    def setUp(self):
        self.payload = Payload()
        self.addCleanup(self.payload.close)
        self.before = self.payload.manifest()

    def run_update(self, hf, download_all=False):
        return update.run(self.payload.root, hf, download_all)

    def test_up_to_date_nothing_changes_and_only_the_settings_are_read(self):
        hf = FakeHuggingFace()
        result = self.run_update(hf)
        self.assertFalse(result['changed'])
        self.assertEqual((result['message'], result['update'], result['newer']), ('', '', ''))
        self.assertIn('Up to date with Hugging Face.', result['report'])
        self.assertEqual(self.payload.manifest(), self.before)
        self.assertEqual([path for _, _, path in hf.fetched], ['inference.yml', 'inference.yml'], 'models not downloaded')
        self.assertEqual(self.payload.leftovers(), [])

    def test_a_newer_commit_with_the_same_files_is_only_noted(self):
        hf = FakeHuggingFace()
        hf.repos[DET] = ('e' * 40, dict(FILES[DET]))
        result = self.run_update(hf)
        self.assertFalse(result['changed'])
        self.assertIn('PP-OCRv5_mobile_det: Hugging Face has a newer commit (eeeeeee), with the same files.', result['report'])
        self.assertEqual(self.payload.manifest(), self.before)

    def test_a_new_model_is_downloaded_at_its_commit_checked_and_replaces_the_copy(self):
        hf = FakeHuggingFace()
        hf.repos[DET] = ('e' * 40, {**FILES[DET], 'inference.onnx': b'det model v2'})
        result = self.run_update(hf)
        self.assertTrue(result['changed'])
        self.assertIn((DET, 'e' * 40, 'inference.onnx'), hf.fetched)
        self.assertEqual(self.payload.read('models/PP-OCRv5_mobile_det.onnx', 'rb'), b'det model v2')
        det = self.payload.manifest()['models'][0]
        self.assertEqual(det['revision'], 'e' * 40)
        self.assertEqual(det['files'][0], {'file': 'PP-OCRv5_mobile_det.onnx', 'from': 'inference.onnx', 'sha256': sha(b'det model v2'), 'size': 12})
        self.assertEqual(self.payload.manifest()['models'][1], self.before['models'][1], 'the other model as it was')
        line = 'PP-OCRv5_mobile_det: ddddddd → eeeeeee on Hugging Face (PP-OCRv5_mobile_det.onnx)'
        self.assertEqual(result['update'], 'glkvm-automations: PaddleOCR models updated (PP-OCRv5_mobile_det: ddddddd → eeeeeee)')
        self.assertTrue(result['message'].startswith('glkvm-automations: PaddleOCR models updated from Hugging Face\n\n'))
        self.assertIn(line, result['report'])
        self.assertIn(line, result['update_body'])
        self.assertIn('This issue is closed as done', result['update_body'])
        done = result['done']  # the comment that marks it done, once committed
        self.assertTrue(done.startswith('Copied to `glkvm-automations/models` in {commit}.'))
        self.assertIn(f"sha256: '{sha(b'det model v2')}'", done)
        self.assertIn(f'https://huggingface.co/{DET}/resolve/{"e" * 40}/inference.onnx', done)
        self.assertIn('https://cdn.jsdelivr.net/gh/helloton/payload@{commit}/glkvm-automations/models/PP-OCRv5_mobile_det.onnx', done)
        self.assertEqual((result['newer'], result['newer_body']), ('', ''), 'no other issue')
        readme = self.payload.read('README.md')
        self.assertIn(f'| `models/PP-OCRv5_mobile_det.onnx` | text detection | [{DET}](https://huggingface.co/{DET}/tree/{"e" * 40})', readme)
        self.assertTrue(readme.endswith(f'{update.TABLE_END}\n\nMore.\n'))
        self.assertEqual(self.payload.leftovers(), [])

    def test_changed_settings_are_pointed_out_with_the_character_list_for_thai(self):
        hf = FakeHuggingFace()
        hf.repos[REC] = ('s' * 40, {**FILES[REC], 'inference.yml': b'rec settings and characters v2'})
        result = self.run_update(hf)
        self.assertTrue(result['changed'])
        self.assertEqual(self.payload.read('models/th_PP-OCRv5_mobile_rec.yml', 'rb'), b'rec settings and characters v2')
        note = 'th_PP-OCRv5_mobile_rec: its inference.yml changed. Check the pre- and post-processing, and the character list, against the userscript before it uses this model.'
        for text in (result['report'], result['message'], result['update_body']):
            self.assertIn(note, text)

    def test_a_download_that_is_not_the_listed_file_changes_nothing(self):
        hf = FakeHuggingFace()
        hf.repos[DET] = ('e' * 40, {**FILES[DET], 'inference.onnx': b'det model v2'})
        hf.served[(DET, 'inference.onnx')] = b'det model v2, altered'
        with self.assertRaisesRegex(update.Problem, 'inference.onnx at e+ is not the file Hugging Face lists'):
            self.run_update(hf)
        self.assertEqual(self.payload.read('models/PP-OCRv5_mobile_det.onnx', 'rb'), FILES[DET]['inference.onnx'])
        self.assertEqual(self.payload.manifest(), self.before)
        self.assertEqual(self.payload.leftovers(), [])

    def test_one_model_failing_leaves_the_other_unchanged_too(self):
        hf = FakeHuggingFace()
        hf.repos[DET] = ('e' * 40, {**FILES[DET], 'inference.onnx': b'det model v2'})
        hf.repos[REC] = ('s' * 40, {**FILES[REC], 'inference.onnx': b'rec model v2'})
        hf.served[(REC, 'inference.onnx')] = b'cut short'
        with self.assertRaises(update.Problem):
            self.run_update(hf)
        self.assertEqual(self.payload.read('models/PP-OCRv5_mobile_det.onnx', 'rb'), FILES[DET]['inference.onnx'])
        self.assertEqual(self.payload.manifest(), self.before)
        self.assertEqual(self.payload.leftovers(), [])

    def test_a_file_gone_from_the_repository_stops_the_update(self):
        hf = FakeHuggingFace()
        hf.repos[REC] = ('s' * 40, {'model.onnx': b'renamed'})
        with self.assertRaisesRegex(update.Problem, f'{REC}: no inference.onnx at s+'):
            self.run_update(hf)
        self.assertEqual(self.payload.manifest(), self.before)

    def test_newer_generations_are_reported_once_and_not_downloaded(self):
        models = [
            'PaddlePaddle/PP-OCRv5_server_det_onnx',  # the same generation
            'PaddlePaddle/PP-OCRv6_small_det_onnx',  # reported before
            'PaddlePaddle/PP-OCRv6_tiny_det_onnx',
            'PaddlePaddle/th_PP-OCRv6_mobile_rec_onnx',
            'PaddlePaddle/th_PP-OCRv6_mobile_rec',  # not ONNX
        ]
        result = self.run_update(FakeHuggingFace(models=models))
        self.assertTrue(result['changed'])
        new = ['PaddlePaddle/PP-OCRv6_tiny_det_onnx', 'PaddlePaddle/th_PP-OCRv6_mobile_rec_onnx']
        self.assertEqual(result['newer'], 'glkvm-automations: newer PaddleOCR models on Hugging Face (PP-OCRv6_tiny_det_onnx, th_PP-OCRv6_mobile_rec_onnx)')
        self.assertEqual(result['message'], f'glkvm-automations: newer PaddleOCR models on Hugging Face noted ({", ".join(new)})')
        for repo in new:
            self.assertIn(f'- [{repo}](https://huggingface.co/{repo})', result['report'])
            self.assertIn(f'- [{repo}](https://huggingface.co/{repo})', result['newer_body'])
        self.assertIn('This issue stays open until you decide.', result['newer_body'])
        self.assertEqual((result['update'], result['done']), ('', ''), 'no update issue')
        self.assertEqual(self.payload.manifest()['newerSeen'], sorted(['PaddlePaddle/PP-OCRv6_small_det_onnx', *new]))
        self.assertFalse(self.run_update(FakeHuggingFace(models=models))['changed'], 'not reported again')

    def test_an_update_and_a_newer_generation_make_two_issues(self):
        hf = FakeHuggingFace(models=['PaddlePaddle/th_PP-OCRv6_mobile_rec_onnx'])
        hf.repos[REC] = ('s' * 40, {**FILES[REC], 'inference.onnx': b'rec model v2'})
        result = self.run_update(hf)
        self.assertEqual(result['update'], 'glkvm-automations: PaddleOCR models updated (th_PP-OCRv5_mobile_rec: rrrrrrr → sssssss)')
        self.assertEqual(result['newer'], 'glkvm-automations: newer PaddleOCR models on Hugging Face (th_PP-OCRv6_mobile_rec_onnx)')
        self.assertTrue(result['message'].startswith('glkvm-automations: PaddleOCR models updated from Hugging Face'))

    def test_download_all_checks_every_file_and_changes_nothing(self):
        hf = FakeHuggingFace()
        result = self.run_update(hf, download_all=True)
        self.assertFalse(result['changed'])
        self.assertEqual(len(hf.fetched), 4)
        self.assertIn('Up to date with Hugging Face, every file downloaded and checked.', result['report'])
        self.assertEqual(self.payload.leftovers(), [])


if __name__ == '__main__':
    unittest.main()
