"""Step 5: rebuild an editable .pptx from a slide image and detector boxes.

Model-agnostic: any detector that gives dict(cls, conf, bbox=[x, y, w, h]) per element
(detector/predict.py JSON, the two-stage model, or hand labels) can feed it.
"""
CLASSES = ["title", "text", "shape", "picture", "icon"]
