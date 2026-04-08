#!/usr/bin/env python3
"""
=============================================================
 Model : Toxic Comment Detector
 File  : toxicity_detector.onnx
 Input : features  shape [1, 5]  float32
 Output: toxicity_score  shape [1, 1]         float32
 Score < 0.5  → CLEAN ✅
 Score ≥ 0.5  → TOXIC 🚫

 Run   : python run_toxicity_detector.py
 Needs : pip install onnxruntime numpy
=============================================================
"""

import numpy as np
import onnxruntime as rt
import os, sys

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "toxicity_detector.onnx")

FEATURES = [
    ('profanity_count', 'Profane words count / 5', '0.0–2.0'),
    ('personal_attacks', 'Personal insult count / 5', '0.0–1.0'),
    ('threat_words', 'Threat word count / 5', '0.0–1.0'),
    ('caps_ratio', 'Uppercase character ratio', '0.0–1.0'),
    ('negative_sentiment', 'Negative sentiment score', '0.0–1.0'),
]

LABEL_LOW  = "CLEAN ✅"
LABEL_HIGH = "TOXIC 🚫"

# ── load model ──────────────────────────────────────────────────────────────
print(f"\nLoading {MODEL_FILE} ...")
try:
    session = rt.InferenceSession(MODEL_FILE)
except Exception as e:
    print(f"  ERROR: {e}")
    sys.exit(1)
print("  Model loaded OK\n")

def predict(values: list) -> dict:
    """
    Run inference.
    Args:
        values: list of 5 floats (in order of FEATURES above)
    Returns:
        dict with keys: score, label, confidence, bar
    """
    x      = np.array([values], dtype=np.float32)
    raw    = float(session.run(None, {"features": x})[0][0][0])
    label  = LABEL_HIGH if raw >= 0.5 else LABEL_LOW
    conf   = raw if raw >= 0.5 else 1.0 - raw
    filled = int(conf * 20)
    bar    = "█" * filled + "░" * (20 - filled)
    return {"score": raw, "label": label, "confidence": conf, "bar": bar}

def show(result: dict, values: list, scenario: str = ""):
    if scenario:
        print(f"  Scenario   : {scenario}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.6f}")
    print()

# ── built-in demo ────────────────────────────────────────────────────────────
SAMPLES = [
    {"label": "Friendly message", "values": [0.0, 0.0, 0.0, 0.05, 0.1], "expected": "CLEAN"},
    {"label": "Toxic abuse", "values": [0.8, 0.6, 0.4, 0.7, 0.9], "expected": "TOXIC"},
    {"label": "Borderline harsh", "values": [0.2, 0.2, 0.0, 0.3, 0.5], "expected": "TOXIC"},
]

print("=" * 60)
print(f"  Toxic Comment Detector — Demo")
print("=" * 60 + "\n")
for s in SAMPLES:
    show(predict(s["values"]), s["values"], s["label"])

# ── interactive prompt ───────────────────────────────────────────────────────
feature_names = [f[0] for f in FEATURES]
print("✏️  Enter {} comma-separated values (or \'quit\'): ".format(5))
print("   Features: " + ", ".join(feature_names) + "\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break
    if not raw:
        continue
    try:
        vals = [float(x.strip()) for x in raw.split(",")]
        if len(vals) != 5:
            print(f"   ⚠  Need exactly 5 values.  Got {len(vals)}.\n")
            continue
        show(predict(vals), vals)
    except ValueError:
        print("   ⚠  Numbers only, please.\n")
