"""Thin wrappers around open-vocabulary detectors with one common interface.

Every detector takes a PIL image and a list of text prompts and returns
``(prompt, [x1, y1, x2, y2], score)`` triples in pixel coordinates.

Heavy libraries (torch, transformers, ultralytics) are imported only when a
detector is created, so the evaluation code works without them.
"""

from __future__ import annotations

from typing import Protocol

from PIL import Image


class Detector(Protocol):
    name: str

    def detect(self, image: Image.Image, prompts: list[str]) -> list[tuple[str, list[float], float]]: ...


def _device(requested: str | None) -> str:
    import torch

    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class OWLv2:
    """Google OWLv2 via Hugging Face transformers."""

    name = "owlv2"

    def __init__(self, checkpoint: str = "google/owlv2-base-patch16-ensemble", device: str | None = None,
                 min_score: float = 0.01):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        self.device = _device(device)
        self.processor = Owlv2Processor.from_pretrained(checkpoint)
        self.model = Owlv2ForObjectDetection.from_pretrained(checkpoint).to(self.device).eval()
        self.min_score = min_score

    def detect(self, image, prompts):
        image = image.convert("RGB")
        w, h = image.size
        inputs = self.processor(text=[prompts], images=image, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square, so boxes are scaled to the padded size, then clipped.
        side = max(w, h)
        # transformers >= 5 moved this method from the processor to its image_processor
        post = getattr(self.processor, "post_process_object_detection", None) or \
            self.processor.image_processor.post_process_object_detection
        res = post(outputs=outputs, target_sizes=self.torch.tensor([[side, side]]), threshold=self.min_score)[0]
        out = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            x1, y1, x2, y2 = box
            box = [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)]
            if box[2] > box[0] and box[3] > box[1]:
                out.append((prompts[label], box, float(score)))
        return out


class GroundingDINO:
    """IDEA-Research Grounding DINO via Hugging Face transformers."""

    name = "grounding-dino"

    def __init__(self, checkpoint: str = "IDEA-Research/grounding-dino-tiny", device: str | None = None,
                 box_threshold: float = 0.05, text_threshold: float = 0.05):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = _device(device)
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).to(self.device).eval()
        self.box_threshold, self.text_threshold = box_threshold, text_threshold

    def _one_prompt(self, image, prompt):
        # Grounding DINO expects lower-case phrases ending with a full stop.
        text = prompt.lower().strip().rstrip(".") + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        kwargs = dict(text_threshold=self.text_threshold, target_sizes=[image.size[::-1]])
        try:  # newer transformers
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_threshold, **kwargs)[0]
        except TypeError:  # older transformers
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=self.box_threshold, **kwargs)[0]
        return [(prompt, b, float(s)) for b, s in zip(res["boxes"].tolist(), res["scores"].tolist())]

    def detect(self, image, prompts):
        image = image.convert("RGB")
        out = []
        # One prompt per call keeps the scores of different prompts comparable.
        for p in prompts:
            out.extend(self._one_prompt(image, p))
        return out


class YOLOWorld:
    """Ultralytics YOLO-World: fast, a good candidate for the robot's computer."""

    name = "yolo-world"

    def __init__(self, checkpoint: str = "yolov8s-worldv2.pt", device: str | None = None, min_score: float = 0.01):
        from ultralytics import YOLOWorld as _YW

        self.model = _YW(checkpoint)
        # Ultralytics does not pick Apple's GPU on its own, so choose it explicitly when available.
        self.device = _device(device)
        self.min_score = min_score
        self._classes: list[str] | None = None

    def detect(self, image, prompts):
        if prompts != self._classes:
            self.model.set_classes(prompts)
            self._classes = list(prompts)
        res = self.model.predict(image.convert("RGB"), conf=self.min_score, verbose=False, device=self.device)[0]
        out = []
        for box, score, cls in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            out.append((prompts[int(cls)], box, float(score)))
        return out


REGISTRY = {"owlv2": OWLv2, "grounding-dino": GroundingDINO, "yolo-world": YOLOWorld}


def build(name: str, **kwargs) -> Detector:
    if name not in REGISTRY:
        raise ValueError(f"Unknown detector '{name}'. Choose from: {', '.join(REGISTRY)}")
    return REGISTRY[name](**kwargs)
