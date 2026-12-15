# PaddleOCR models for GLKVM Automations

Unchanged copies of two of PaddlePaddle's PP-OCRv5 ONNX models, kept here so that
[GLKVM Automations](https://github.com/helloton/glkvm-automations) can download them through
[jsDelivr](https://www.jsdelivr.com/) on networks that block Hugging Face's file servers. The userscript tries
Hugging Face first, then this copy, and uses a file only when its SHA-256 is the one below.

| File                                 | What it is             | From (Hugging Face, at this revision)                                                                                                                                      | Bytes     | SHA-256                                                            |
| ------------------------------------ | ---------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- | ------------------------------------------------------------------ |
| `models/PP-OCRv5_mobile_det.onnx`    | text detection         | [PaddlePaddle/PP-OCRv5_mobile_det_onnx](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/tree/e6f4fa85f00e168c862bc462aebca69eef9b3d3d) `inference.onnx`      | 4,826,518 | `a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d` |
| `models/th_PP-OCRv5_mobile_rec.onnx` | text recognition, Thai | [PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/th_PP-OCRv5_mobile_rec_onnx/tree/1d4adbbafb1034a2fd6618498575b81ea7b69f69) `inference.onnx` | 7,891,015 | `27618be66018f8598ac0a526a593f9f1cebf794e7eded93428e8fb016e537f5f` |

Check a copy, from this folder:

```sh
sha256sum models/*.onnx
```

The files are served at `https://cdn.jsdelivr.net/gh/helloton/payload@<commit>/glkvm-automations/models/<file>`, with
the commit that added them, so that what is served never changes.

## Licence

The models are PaddlePaddle's ([PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)), under the Apache License 2.0
(`LICENSE` in this folder, as in the PaddleOCR repository). They are redistributed here unchanged.
