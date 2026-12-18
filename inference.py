import os
import threading
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import torchvision.models as models
from PIL import Image
import onnxruntime as ort
from huggingface_hub import hf_hub_download

# ==========================================
# CẤU HÌNH REPO
# ==========================================
REPO_ID = "biometric-ai-lab/Face_Recognition"
FACE_MODEL_REVISION = "89cf83c08cbcaa44dfa5c0787db2765a7c07afd8"
FACE_MODEL_VERSION = f"Face_Recognition@{FACE_MODEL_REVISION[:12]}"
RECOG_FILENAME = "pytorch_model.bin"
YOLO_FILENAME = "yolov8s-face-lindevs.onnx"

YUNET_REPO_ID = "opencv/face_detection_yunet"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_REVISION = "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310"

SFACE_REPO_ID = "opencv/face_recognition_sface"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
SFACE_REVISION = "3d7082438a6e4551e840c9b2bb60b71e8da4b524"

SFACE_MODEL_VERSION = f"SFace2021dec+YuNet2023mar@{SFACE_REVISION[:8]}+{YUNET_REVISION[:8]}"


def cosine_similarity_from_embeddings(a, b) -> float:
    """Return cosine similarity (dot product) of two L2-normalized embedding vectors."""
    vec_a = np.asarray(a, dtype=np.float32)
    vec_b = np.asarray(b, dtype=np.float32)
    return float(np.dot(vec_a, vec_b))


class NoFaceDetectedError(Exception):
    """Raised when no face bounding box meets the detector confidence threshold."""


# ==========================================
# 1. MODEL ARCHITECTURE
# ==========================================
class FaceRecognitionModel(nn.Module):
    def __init__(self):
        super(FaceRecognitionModel, self).__init__()
        self.backbone = models.wide_resnet101_2(weights=None)
        self.backbone.fc = nn.Identity()
        self.embed = nn.Sequential(
            nn.Linear(2048, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
        )

    def forward(self, img):
        features = self.backbone(img)
        embedding = self.embed(features)
        return F.normalize(embedding, p=2, dim=1)


# ==========================================
# 2. YOLO DETECTOR
# ==========================================
class YOLOFaceDetector:
    def __init__(self, model_path, conf_threshold=0.5):
        # Force CPU provider for maximum compatibility on local runs
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [output.name for output in self.session.get_outputs()]
        self.conf_threshold = conf_threshold
        self.input_size = 640

    def detect_extract_face(self, image_pil, expand_ratio=0.0):
        image_np = np.array(image_pil)
        image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        img_height, img_width = image_bgr.shape[:2]

        img_resized = cv2.resize(image_bgr, (self.input_size, self.input_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        img_batch = np.expand_dims(img_transposed, axis=0)

        outputs = self.session.run(self.output_names, {self.input_name: img_batch})
        predictions = outputs[0]

        if len(predictions.shape) == 3:
            predictions = predictions[0].T

        best_face = None
        max_area = 0

        for pred in predictions:
            conf = pred[4]
            if conf > self.conf_threshold:
                x_center, y_center, w, h = pred[:4]

                x_center = x_center * img_width / self.input_size
                y_center = y_center * img_height / self.input_size
                w = w * img_width / self.input_size
                h = h * img_height / self.input_size

                x1 = int(x_center - w / 2)
                y1 = int(y_center - h / 2)
                x2 = int(x_center + w / 2)
                y2 = int(y_center + h / 2)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(img_width, x2)
                y2 = min(img_height, y2)

                area = (x2 - x1) * (y2 - y1)

                if area > max_area:
                    max_area = area
                    best_face = (x1, y1, x2, y2)

        if best_face:
            x1, y1, x2, y2 = best_face

            if expand_ratio != 0:
                w_box = x2 - x1
                h_box = y2 - y1
                pad = int(expand_ratio * max(w_box, h_box))
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(img_width, x2 + pad)
                y2 = min(img_height, y2 + pad)

            return image_pil.crop((x1, y1, x2, y2))

        return None


# ==========================================
# 3. FACE ANALYSIS WRAPPER
# ==========================================
class FaceAnalysis:
    def __init__(self, device=None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Initializing Face Analysis on {self.device}...")

        try:
            print(f"Checking models from {REPO_ID}...")
            recog_path = hf_hub_download(repo_id=REPO_ID, filename=RECOG_FILENAME, revision=FACE_MODEL_REVISION)
            yolo_path = hf_hub_download(repo_id=REPO_ID, filename=YOLO_FILENAME, revision=FACE_MODEL_REVISION)
        except Exception as e:
            raise RuntimeError(f"Failed to download models from Hugging Face Hub.\nError: {e}")

        self.yolo = YOLOFaceDetector(yolo_path, conf_threshold=0.5)
        self.model = FaceRecognitionModel().to(self.device)

        checkpoint = torch.load(recog_path, map_location=self.device)
        if 'model' in checkpoint:
            self.model.load_state_dict(checkpoint['model'])
        elif 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)

        self.model.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        print("Face Recognition Local Model Loaded successfully!")

    def _process_image_with_box(self, image_source, expand_ratio=0.0):
        if isinstance(image_source, str):
            if not os.path.exists(image_source):
                raise FileNotFoundError(f"Image not found: {image_source}")
            img_pil = Image.open(image_source).convert('RGB')
        elif isinstance(image_source, Image.Image):
            img_pil = image_source.convert('RGB')
        elif isinstance(image_source, np.ndarray):
            img_pil = Image.fromarray(cv2.cvtColor(image_source, cv2.COLOR_BGR2RGB))
        else:
            raise ValueError("Input must be filepath, PIL Image, or Numpy Array")

        face_crop = self.yolo.detect_extract_face(img_pil, expand_ratio=expand_ratio)
        if face_crop is None:
            raise NoFaceDetectedError("No face detected in image.")
        box_width = int(face_crop.width)
        img_tensor = self.transform(face_crop).unsqueeze(0).to(self.device)

        with torch.no_grad():
            embedding = self.model(img_tensor)

        return embedding, box_width

    def process_image(self, image_source, expand_ratio=0.0):
        embedding, _ = self._process_image_with_box(image_source, expand_ratio=expand_ratio)
        return embedding

    def embed(
        self,
        image_source,
        expand_ratio: float = 0.01,
        return_box_width: bool = False,
    ) -> list[float] | tuple[list[float], int]:
        """Detect the face and return a 512-dim L2-normalized embedding (and optionally face box width)."""
        embedding, box_width = self._process_image_with_box(image_source, expand_ratio=expand_ratio)
        vec = [float(x) for x in embedding.squeeze(0).detach().cpu().tolist()]
        if return_box_width:
            return vec, box_width
        return vec

    def compare(self, img1, img2, threshold=0.45, expand_ratio=0.01):
        emb1 = self.process_image(img1, expand_ratio)
        emb2 = self.process_image(img2, expand_ratio)

        similarity = F.cosine_similarity(emb1, emb2).item()
        is_same = similarity > threshold

        return similarity, is_same


class SFaceAnalysis:
    """OpenCV YuNet + SFace face detection and 128-dim L2-normalized embedding backend."""

    def __init__(self, score_threshold: float = 0.6, nms_threshold: float = 0.3, top_k: int = 5000):
        try:
            print(f"Checking YuNet/SFace models ({SFACE_MODEL_VERSION})...")
            yunet_path = hf_hub_download(
                repo_id=YUNET_REPO_ID,
                filename=YUNET_FILENAME,
                revision=YUNET_REVISION,
            )
            sface_path = hf_hub_download(
                repo_id=SFACE_REPO_ID,
                filename=SFACE_FILENAME,
                revision=SFACE_REVISION,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download YuNet/SFace models from Hugging Face Hub.\nError: {e}")

        self.detector = cv2.FaceDetectorYN.create(
            yunet_path,
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
        self._lock = threading.Lock()
        print("OpenCV YuNet + SFace models loaded successfully!")

    @staticmethod
    def _to_bgr(image_source) -> np.ndarray:
        if isinstance(image_source, str):
            if not os.path.exists(image_source):
                raise FileNotFoundError(f"Image not found: {image_source}")
            with Image.open(image_source) as im:
                rgb = np.asarray(im.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if isinstance(image_source, Image.Image):
            rgb = np.asarray(image_source.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if isinstance(image_source, np.ndarray):
            if image_source.ndim == 2:
                return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
            return image_source.copy()
        raise ValueError("Input must be filepath, PIL Image, or Numpy Array")

    def extract_face(self, image_source) -> dict:
        """Detect largest face, return normalized 128-d embedding, bbox [x, y, w, h], box width, and BGR image."""
        bgr = self._to_bgr(image_source)
        img_h, img_w = bgr.shape[:2]

        with self._lock:
            self.detector.setInputSize((img_w, img_h))
            _, faces = self.detector.detect(bgr)
            if faces is None or len(faces) == 0:
                raise NoFaceDetectedError("No face detected in image.")
            best_face = max(faces, key=lambda f: float(f[2]) * float(f[3]))
            face_box = [float(best_face[0]), float(best_face[1]), float(best_face[2]), float(best_face[3])]
            box_width = max(1, int(round(float(best_face[2]))))
            aligned = self.recognizer.alignCrop(bgr, best_face)
            feat = self.recognizer.feature(aligned)

        vec = np.asarray(feat, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            raise RuntimeError("SFace produced a zero-norm embedding vector.")
        vec = vec / norm
        return {
            "embedding": [float(x) for x in vec.tolist()],
            "face_box": face_box,
            "face_box_w": box_width,
            "bgr": bgr,
        }

    def embed(
        self,
        image_source,
        expand_ratio: float = 0.01,
        return_box_width: bool = False,
    ) -> list[float] | tuple[list[float], int]:
        """Detect the largest face with YuNet, align, extract SFace features, and L2-normalize to 128 floats."""
        _ = expand_ratio  # Kept for signature compatibility with FaceAnalysis.embed
        extracted = self.extract_face(image_source)
        if return_box_width:
            return extracted["embedding"], extracted["face_box_w"]
        return extracted["embedding"]


class PassiveLivenessChecker:
    """
    Passive face anti-spoofing using vendored Silent-Face-Anti-Spoofing MiniFASNet models
    (2.7_80x80_MiniFASNetV2 + 4_0_0_80x80_MiniFASNetV1SE) on CPU.
    """

    def __init__(self, model_dir: str | None = None):
        from collections import OrderedDict
        from antispoof import CropImage, MODEL_MAPPING, get_kernel, parse_model_name
        from scripts.download_models import ANTISPOOF_FILES, download_antispoof_models

        self.device = torch.device("cpu")
        self._cropper = CropImage()
        self._models: list[tuple[torch.nn.Module, int, int, float | None]] = []

        if model_dir is None:
            model_paths = download_antispoof_models()
            ordered_paths = [model_paths[name] for name in ANTISPOOF_FILES]
        else:
            ordered_paths = [os.path.join(model_dir, name) for name in ANTISPOOF_FILES]

        for path in ordered_paths:
            model_name = os.path.basename(str(path))
            h_input, w_input, model_type, scale = parse_model_name(model_name)
            kernel_size = get_kernel(h_input, w_input)
            model = MODEL_MAPPING[model_type](conv6_kernel=kernel_size).to(self.device)
            state_dict = torch.load(str(path), map_location=self.device)
            first_key = next(iter(state_dict))
            if first_key.startswith("module."):
                clean_state = OrderedDict((k[7:], v) for k, v in state_dict.items())
                model.load_state_dict(clean_state)
            else:
                model.load_state_dict(state_dict)
            model.eval()
            self._models.append((model, w_input, h_input, scale))

    def score(self, image_bgr: np.ndarray, face_box) -> float:
        """
        Return real_score in [0, 1] (probability of class index 1 = Real Face, averaged across both models
        per test.py: sum of softmax outputs divided by model count).
        """
        bbox = [int(round(float(v))) for v in face_box[:4]]
        bbox[2] = max(1, bbox[2])
        bbox[3] = max(1, bbox[3])

        prediction = np.zeros((1, 3), dtype=np.float64)
        for model, out_w, out_h, scale in self._models:
            patch = self._cropper.crop(
                org_img=image_bgr,
                bbox=bbox,
                scale=scale,
                out_w=out_w,
                out_h=out_h,
                crop=(scale is not None),
            )
            # Matches Silent-Face-Anti-Spoofing/src/data_io/functional.py:to_tensor (BGR float in 0..255, no /255)
            tensor = torch.from_numpy(patch.transpose((2, 0, 1))).float().unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = model(tensor)
                probs = F.softmax(logits, dim=1).cpu().numpy()
            prediction += probs

        return float(prediction[0][1] / len(self._models))
