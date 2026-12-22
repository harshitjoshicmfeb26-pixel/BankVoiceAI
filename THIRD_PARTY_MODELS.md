# Third-Party Models & Licences

This file documents the third-party face detection and face recognition models evaluated or used by NidhiVani AI, including exact pinned Hugging Face revisions and licence terms verified directly from each repository.

| Model | Repository URL | Pinned Revision | File(s) | Licence (Verified in Repository) |
| --- | --- | --- | --- | --- |
| OpenCV YuNet (`face_detection_yunet_2023mar`) | https://huggingface.co/opencv/face_detection_yunet | `3cc26e7f1014a5ee5d74a42acee58bafc9d0a310` | `face_detection_yunet_2023mar.onnx` | **MIT License** (`LICENSE`: Copyright (c) 2020 Shiqi Yu; confirmed in `README.md`) |
| OpenCV SFace (`face_recognition_sface_2021dec`) | https://huggingface.co/opencv/face_recognition_sface | `3d7082438a6e4551e840c9b2bb60b71e8da4b524` | `face_recognition_sface_2021dec.onnx` | **Apache License 2.0** (`LICENSE` and `README.md`) |
| Silent-Face-Anti-Spoofing (`MiniFASNetV2`, `MiniFASNetV1SE`) | https://github.com/minivision-ai/Silent-Face-Anti-Spoofing | `b6d5f04ad78778917853b25c778acef6d5626d15` | `resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth`, `resources/anti_spoof_models/4_0_0_80x80_MiniFASNetV1SE.pth` | **Apache License 2.0** (`LICENSE`) |
| Biometric AI Lab Face Recognition (Legacy, Wide ResNet-101-2 + YOLOv8s-face) | https://huggingface.co/biometric-ai-lab/Face_Recognition | `89cf83c08cbcaa44dfa5c0787db2765a7c07afd8` | `pytorch_model.bin`, `yolov8s-face-lindevs.onnx` | **Apache 2.0 / MIT (mixed metadata)** (`README.md` YAML front-matter specifies `license: apache-2.0`, while the `README.md` badge shows `License-MIT`; no root `LICENSE` file in repo) |

## Bundled Security Datasets & Licences

| Dataset | Repository URL | Pinned Revision | File(s) | Licence (Verified in Repository) |
| --- | --- | --- | --- | --- |
| SecLists Top 10,000 Common Passwords (`xato-net-10-million-passwords-10000.txt`, bundled at `data/security/common_passwords.txt`) | https://github.com/danielmiessler/SecLists | `c205c36a445bff37f8e58a9ec829105cd4975c58` | `Passwords/Common-Credentials/xato-net-10-million-passwords-10000.txt` | **MIT License** (`LICENSE`: Copyright (c) 2018 Daniel Miessler) |
