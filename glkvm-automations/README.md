# PaddleOCR models for GLKVM Automations

Unchanged copies of two of PaddlePaddle's PP-OCRv5 ONNX models, with their settings, kept here so that
[GLKVM Automations](https://github.com/helloton/glkvm-automations) can download them through
[jsDelivr](https://www.jsdelivr.com/) on networks that block Hugging Face's file servers. The userscript tries
Hugging Face first, then this copy, and uses a file only when its SHA-256 is the one it is pinned to.

<!-- models: written by .github/scripts/glkvm_automations_paddleocr.py -->

| File | What it is | From (Hugging Face, at this revision) | Bytes | SHA-256 |
| --- | --- | --- | --- | --- |
| `models/PP-OCRv5_mobile_det.onnx` | text detection | [PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/tree/e6f4fa85f00e168c862bc462aebca69eef9b3d3d) `inference.onnx` | 4,826,518 | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` |
| `models/PP-OCRv5_mobile_det.yml` | its pre- and post-processing | [PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/tree/e6f4fa85f00e168c862bc462aebca69eef9b3d3d) `inference.yml` | 903 | `98069072e1b6b37d727fd9d9f11725faa46d6ea0de012f2ed26caea011c37699` |
| `models/th_PP-OCRv5_mobile_rec.onnx` | text recognition, Thai | [PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx/tree/1d4adbbafb1034a2fd6618498575b81ea7b69f69) `inference.onnx` | 7,891,015 | `27618be66018f8598ac0a526a593f9f1cebf794e7eded93428e8fb016e537f5f` |
| `models/th_PP-OCRv5_mobile_rec.yml` | its pre- and post-processing, and character list | [PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx/tree/1d4adbbafb1034a2fd6618498575b81ea7b69f69) `inference.yml` | 4,667 | `f6ba7fefc38ca1ff398ddafa75d67d16e0b3757c4e6c833adffee98a981766c9` |

<!-- /models -->

Check a copy, from this folder:

```sh
sha256sum models/*.onnx
```

The files are served at `https://cdn.jsdelivr.net/gh/helloton/payload@<commit>/glkvm-automations/models/<file>`, with
the commit that added them, so that what is served never changes.

## Kept up to date

Every Monday (and when run by hand, in Actions), the workflow
[glkvm-automations PaddleOCR models](../.github/workflows/glkvm-automations-paddleocr.yml) compares each model's newest
commit on Hugging Face with the one its copies came from (`models/manifest.json`):

- A changed model file or `inference.yml` is downloaded at that commit and checked against the SHA-256 and size Hugging
  Face lists. A new issue is opened for the update; the copy replaces the old one, with this table and the manifest, in
  one commit; the issue is then closed as done, with the new pins for the userscript (which keeps loading the files it
  is pinned to until it is updated). If the copy does not finish, the issue stays open and says so, and the next run
  carries on in it. A changed `inference.yml` (the pre- and post-processing and, for recognition, the character list)
  is pointed out: the userscript's settings must match it.
- A newer generation of a model (another repository, such as PP-OCRv6 for PP-OCRv5) is reported in an issue, once, and
  not downloaded: the userscript needs changes for it. That issue stays open until you close it.

Nothing is changed when a download fails or does not match. `models/manifest.json` lists the copies and the newer
generations already reported.

## Licence

The models are PaddlePaddle's ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)), under the Apache License 2.0
(`LICENSE` in this folder, as in the PaddleOCR repository). They are redistributed here unchanged.
