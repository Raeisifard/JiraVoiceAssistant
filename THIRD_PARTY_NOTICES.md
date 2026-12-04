# Third-Party Notices

This project uses third-party software and machine-learning assets.
Each component remains subject to its own license and applicable notices.

## 1. Persian Pocket-TTS model and ONNX package

- ONNX package: https://huggingface.co/Nimaone/pocket-tts-farsi-v2-onnx
- Pinned revision: `b9a23e69be8ece0f67a55c015491ded9c61f4a82`
- Original Persian model: https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2
- Original model revision used for the normalizer:
  `a5918077102328494598234ad385fe7ff7f3c898`
- License: Creative Commons Attribution-NonCommercial 4.0 International
  (CC-BY-NC-4.0)
- Original model/training attribution: `mallahyari`
- Training code and pipeline: https://github.com/mallahyari/pocket-tts

The ONNX package is a conversion of the original Persian TTS model.
The publisher identifies the model as non-commercial and states that
commercial use of the model output is not permitted. Do not use or distribute
these model assets or their outputs for commercial purposes without obtaining
the necessary permission from the rights holders.

License: https://creativecommons.org/licenses/by-nc/4.0/

## 2. Persian G2P model

- Model: https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF
- Original project: https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian
- Attribution: Elnaz Rahmati and colleagues
- License identified by the upstream project: MIT
- Copyright notice identified by the upstream project: Copyright 2025 Elnaz Rahmati

The upstream project describes the Hugging Face package as a repackaging
of the original G2P model. Preserve the original attribution and MIT license
when redistributing the applicable G2P materials.

## 3. Pocket-TTS base library

- Project: https://pypi.org/project/pocket-tts/
- Version referenced by the upstream Persian TTS project: 3.1.0
- Creator: Kyutai
- License identified by the upstream project: MIT
- Website: https://kyutai.org

The ONNX runtime path in this project uses the upstream Persian ONNX
implementation. Verify the license of any separately installed or
redistributed base-library package.

## 4. Persian TTS implementation and voice sample

- Source project: https://github.com/nimaone/persian_tts
- Source revision used: `660adffa554ee3fe248d6fa3a10a82e45797385c`
- Project owner has granted permission for this project's use of the
  relevant source code and `female_narration.wav` voice sample.

This permission is specific to the permission received by the project owner.
It must not be interpreted as a general license or permission to redistribute
the source code or voice sample publicly. The voice sample is excluded from
this repository and is obtained separately by the download script.

The permission for the implementation and voice sample does not change,
replace, or override the separate CC-BY-NC-4.0 terms applicable to the
Persian TTS model assets.

## 5. Nemotron Persian ASR model

- Model repository:
  https://huggingface.co/Nimaone/nemotron-asr-streaming-farsi-onnx
- Pinned revision: `7abad8436a3368b744ca4cafa3a10a82e45797385c`
- License: OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)
- Fine-tuned from:
  https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
- Fine-tuning and evaluation framework: NVIDIA NeMo Speech 3.0.0 (Apache-2.0)

The model repository's NOTICE identifies these fine-tuning datasets:

- `farsi-asr/farsi-asr-dataset` — MIT
- `PerSets/youtube-persian-asr` — CC0
- `PerSets/filimo-persian-asr` — CC0
- `MahtaFetrat/Mana-TTS` — CC0

The Nemotron model download script retrieves the model repository's
LICENSE and NOTICE files alongside the model assets. Retain those files
and all applicable origin and copyright notices when redistributing
any portion of the model materials.

## 6. Downloaded assets and repository policy

Model weights, ONNX binaries, downloaded voice samples, caches, recordings,
and generated audio are not committed to this Git repository.

The download scripts pin source revisions and verify model files using
SHA-256 checksums. Downloaded assets remain subject to the licenses and
permissions of their respective sources, regardless of this project's
repository visibility.

This notice is a project-level attribution summary. It does not replace
the complete license texts, upstream notices, or the need to verify rights
for a particular use or redistribution.