"""
Run this on your PC (where the .pkl file is):

    pip install scikit-learn skl2onnx onnxruntime numpy
    python export_model.py

It creates:
    model.onnx    - the same model, converted for the browser
    labels.json   - class index -> word, same mapping the desktop app uses

Then copy both files next to index.html.
"""

import json
import pickle
import sys

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx

MODEL_PATH = "hand_gesture_model_main_DrHeHoIcTh.pkl"

# Same dictionary as hand_gesture_app.py. Only used when the model's classes
# are integers (the desktop app indexes this dict with argmax).
LABELS = {
    0: "drink",
    1: "hello",
    2: "hot",
    3: "iced",
    4: "thanks",
}

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

n_features = int(getattr(model, "n_features_in_", 42))
if n_features != 42:
    sys.exit(f"Expected 42 features, model wants {n_features}")

if not hasattr(model, "predict_proba"):
    sys.exit("Model has no predict_proba(); the web app needs probabilities.")

classes = list(model.classes_)
print("Model classes:", classes)

# ---------- labels ----------
if all(isinstance(c, str) for c in classes):
    labels = [str(c) for c in classes]
else:
    labels = [LABELS.get(i, str(i)) for i in range(len(classes))]

print("Labels used  :", labels)

with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(labels, f, ensure_ascii=False)

# ---------- convert to ONNX ----------
sample = np.zeros((1, n_features), dtype=np.float32)

# onnxruntime-web 1.18 (used by index.html) only understands opset <= 21 and
# older IR versions. Newer skl2onnx/onnx releases default to opset 22 / IR 10,
# which makes the browser fail with a numeric error like "9383152".
try:
    onx = to_onnx(
        model,
        sample,
        options={id(model): {"zipmap": False}},  # plain probability array
        target_opset={"": 15, "ai.onnx.ml": 3},
    )
except Exception as e:
    print("Opset 15 export failed, retrying with default opset:", e)
    onx = to_onnx(
        model,
        sample,
        options={id(model): {"zipmap": False}},
    )

onx.ir_version = 8

print("IR version:", onx.ir_version,
      "| opsets:", [(o.domain or "ai.onnx", o.version) for o in onx.opset_import])

with open("model.onnx", "wb") as f:
    f.write(onx.SerializeToString())

print("Saved model.onnx and labels.json")

# ---------- verify against the original pickle ----------
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
output_names = [o.name for o in sess.get_outputs()]
prob_name = next((n for n in output_names if "prob" in n.lower()), output_names[-1])

rng = np.random.default_rng(0)
# Features are min-shifted landmarks, so they live roughly in 0..0.6
X = (rng.random((500, n_features)) * 0.6).astype(np.float32)

onnx_probs = sess.run([prob_name], {input_name: X})[0]
sk_probs = model.predict_proba(X)

max_diff = float(np.abs(onnx_probs - sk_probs).max())
agree = float((onnx_probs.argmax(1) == sk_probs.argmax(1)).mean())

print(f"Max probability difference : {max_diff:.6f}")
print(f"Argmax agreement           : {agree:.1%}")

if agree < 0.99:
    print("WARNING: ONNX output differs from the pickle. Do not deploy yet.")
else:
    print("OK: ONNX model matches the pickle.")