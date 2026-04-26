"""Zero-shot evaluation: run Qwen2-VL on unseen VQA-RAD questions and test the probe.

Pipeline:
  1. Load VQA-RAD questions NOT used in training (HuggingFace test split).
  2. Run Qwen2-VL .generate() to get the model's actual answer for each question.
  3. Score each answer vs gold using standard VQA-RAD metrics:
       - Closed-ended (yes/no): exact match accuracy
       - Open-ended: token recall (proportion of gold tokens in prediction)
       label=0 (correct)       if exact_match OR token_recall >= threshold
       label=1 (hallucinated)  otherwise
  4. Extract hidden states from those same (image, question, qwen_answer) triples.
  5. Apply the Stage-2 probe → report AUC.

Usage:
    python -m fine_tuned.test.blip_inference_eval \
        --checkpoint outputs/checkpoints/stage2_hallucination_qwen/best_model.pt \
        --output outputs/eval/qwen_inference \
        --device cuda --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import re
import string
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score

from medvqa_probe.utils.logging import setup_logging

logger = setup_logging(name=__name__)

MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"       # both inference and feature extraction
LAYERS = [7, 14, 21]
TOKEN_RECALL_THRESHOLD = 0.5  # token recall threshold for "correct" (open-ended)


# ---------------------------------------------------------------------------
# Text-based answer scoring (standard VQA-RAD: accuracy + token recall)
# ---------------------------------------------------------------------------

def _normalize_answer(text: str) -> str:
    """Normalize answer text: lowercase, strip articles/punctuation/whitespace."""
    text = text.lower().strip()
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    # Collapse whitespace
    text = " ".join(text.split())
    return text


def _is_closed_ended(gold: str) -> bool:
    """Check if question has a closed-ended (yes/no) answer."""
    return _normalize_answer(gold) in ("yes", "no")


def _token_recall(pred: str, gold: str) -> float:
    """Token-level recall: proportion of gold tokens present in prediction.

    This is the standard VQA-RAD metric for open-ended questions
    (see LLaVA-Med, R-LLaVA, etc.).
    """
    pred_tokens = _normalize_answer(pred).split()
    gold_tokens = _normalize_answer(gold).split()
    if not gold_tokens:
        return float(not pred_tokens)
    hits = sum(1 for t in gold_tokens if t in pred_tokens)
    return hits / len(gold_tokens)


def _score_answer(pred: str, gold: str) -> tuple[bool, float]:
    """Score predicted answer against gold using standard VQA-RAD metrics.

    - Closed-ended (yes/no): exact match accuracy
    - Open-ended: token recall >= threshold

    Returns (is_correct, token_recall).
    """
    norm_pred = _normalize_answer(pred)
    norm_gold = _normalize_answer(gold)

    if _is_closed_ended(gold):
        # Closed-ended: check if prediction contains the correct yes/no
        is_correct = (norm_gold in norm_pred.split()) or (norm_pred == norm_gold)
        recall = 1.0 if is_correct else 0.0
    else:
        # Open-ended: token recall (standard VQA-RAD metric)
        recall = _token_recall(pred, gold)
        is_correct = recall >= TOKEN_RECALL_THRESHOLD

    return is_correct, recall


# ---------------------------------------------------------------------------
# Qwen2-VL inference + scoring
# ---------------------------------------------------------------------------

def _run_qwen_inference(
    records: list[dict],
    image_cache_dir: Path,
    device: str,
    dtype: torch.dtype,
) -> list[dict]:
    """Run Qwen2-VL on each VQA-RAD question and score with text matching.

    Returns list of dicts with keys:
        question, gold_answer, blip_answer (qwen's answer), token_f1,
        label (0=correct, 1=hallucinated), image_path
    """
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info

    image_cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Qwen2-VL model for inference: %s", MODEL_ID)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=dtype, low_cpu_mem_usage=True,
    ).to(device).eval()

    results = []
    skipped = 0
    for i, rec in enumerate(records):
        pil_image = rec.get("image")
        if pil_image is None:
            skipped += 1
            continue

        question = str(rec.get("question", ""))
        gold = str(rec.get("answer", ""))
        if not question or not gold:
            skipped += 1
            continue

        # Cache image to disk for feature extraction later.
        img_cache_path = image_cache_dir / f"vqarad_test_{i}.jpg"
        if not img_cache_path.exists():
            pil_image.convert("RGB").save(str(img_cache_path))

        try:
            image = pil_image.convert("RGB")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": f"Answer this medical question briefly: {question}"},
                    ],
                }
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=64)
            # Trim input tokens from generated output.
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            qwen_answer = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True
            )[0].strip()

            is_correct, recall = _score_answer(qwen_answer, gold)
            label = 0 if is_correct else 1

            results.append({
                "image_path": str(img_cache_path),
                "question": question,
                "gold_answer": gold,
                "blip_answer": qwen_answer,  # keep key name for compat
                "token_recall": round(recall, 4),
                "label": label,
            })

            if (i + 1) % 50 == 0:
                n_correct = sum(1 for r in results if r["label"] == 0)
                logger.info(
                    "Processed %d / %d  |  Qwen2-VL accuracy: %.1f%%  |  avg token recall: %.3f",
                    i + 1, len(records),
                    100 * n_correct / len(results),
                    sum(r["token_recall"] for r in results) / len(results),
                )

        except Exception as e:
            logger.warning("Error on record %d: %s", i, e)
            continue

    logger.info("Inference done. Skipped %d. Got %d results.", skipped, len(results))
    n_correct = sum(1 for r in results if r["label"] == 0)
    logger.info(
        "Qwen2-VL accuracy: %.1f%% (%d / %d correct)",
        100 * n_correct / max(len(results), 1), n_correct, len(results),
    )
    return results


# ---------------------------------------------------------------------------
# Feature extraction from inference results
# ---------------------------------------------------------------------------

def _extract_features(
    results: list[dict],
    device: str,
    dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract probe features for each (image, question, qwen_answer) triple."""
    from medvqa_probe.models.base_vqa_model import HFVLMModel
    from medvqa_probe.utils.config import ExtractionConfig

    dtype_str = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}.get(dtype, "bfloat16")

    cfg = ExtractionConfig(
        model_name_or_path=MODEL_ID,
        layers=LAYERS,
        segments=["vision", "question", "answer"],
        pooling="mean",
        device=device,
        dtype=dtype_str,
    )

    vqa_model = HFVLMModel()
    vqa_model.load(cfg)

    features_list = []
    labels_list = []
    skipped = 0

    for i, res in enumerate(results):
        try:
            image = Image.open(res["image_path"]).convert("RGB")
            out = vqa_model.forward(image, res["question"], res["blip_answer"])

            seg_vecs = []
            for layer_idx in LAYERS:
                acts = out.activations.get(layer_idx)
                if acts is None:
                    continue
                acts_np = acts.squeeze(0).float().cpu().numpy()
                for mask in [out.vision_mask, out.question_mask, out.answer_mask]:
                    if mask is not None:
                        seg_acts = acts_np[mask.cpu().numpy().astype(bool)]
                        seg_vecs.append(seg_acts.mean(axis=0) if len(seg_acts) > 0
                                        else np.zeros(acts_np.shape[-1]))
                    else:
                        seg_vecs.append(np.zeros(acts_np.shape[-1]))

            if not seg_vecs:
                skipped += 1
                continue

            features_list.append(np.concatenate(seg_vecs))
            labels_list.append(res["label"])

            if (i + 1) % 100 == 0:
                logger.info("Extracted features %d / %d", i + 1, len(results))

        except Exception as e:
            logger.warning("Feature extraction error on %d: %s", i, e)
            skipped += 1
            continue

    logger.info("Feature extraction done. Skipped %d. Got %d feature vectors.", skipped, len(features_list))
    return np.stack(features_list), np.array(labels_list)


# ---------------------------------------------------------------------------
# Probe evaluation
# ---------------------------------------------------------------------------

def _eval_probe(
    features: np.ndarray,
    labels: np.ndarray,
    checkpoint_path: str,
    device: str,
) -> dict:
    """Load Stage-2 probe checkpoint and evaluate on the features."""
    from medvqa_probe.models.mlp_classifier import MLPClassifier
    from medvqa_probe.utils.config import ClassifierConfig

    raw = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Training saves either a bare state_dict or a wrapped dict.
    if isinstance(raw, dict) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
        classifier_cfg = raw.get("classifier_config", {})
        temperature = raw.get("temperature", 1.0)
    else:
        state_dict = raw
        classifier_cfg = {}
        temperature = 1.0

    cfg = ClassifierConfig(
        input_dim=features.shape[1],
        hidden_dim=classifier_cfg.get("hidden_dim", 1024),
        num_layers=classifier_cfg.get("num_layers", 3),
        dropout=classifier_cfg.get("dropout", 0.30),
        num_classes=1,
    )
    probe = MLPClassifier(cfg).to(device).eval()
    probe.load_state_dict(state_dict, strict=False)

    X = torch.tensor(features, dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = probe(X).squeeze(-1).cpu().numpy()
    probs = torch.sigmoid(torch.tensor(logits / temperature)).numpy()

    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    try:
        auc = roc_auc_score(labels, probs)
    except Exception:
        auc = float("nan")

    n0 = int((labels == 0).sum())
    n1 = int((labels == 1).sum())
    logger.info("=== QWEN2-VL INFERENCE EVAL ===")
    logger.info("  Samples: %d correct (0) + %d hallucinated (1)", n0, n1)
    logger.info("  Probe accuracy:  %.4f", acc)
    logger.info("  Probe ROC-AUC:   %.4f", auc)
    logger.info("  Baseline (majority class): %.4f", max(n0, n1) / (n0 + n1))

    return {
        "n_correct_blip": n0,
        "n_hallucinated_blip": n1,
        "probe_accuracy": float(acc),
        "probe_roc_auc": float(auc),
        "majority_baseline": max(n0, n1) / (n0 + n1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global TOKEN_RECALL_THRESHOLD

    parser = argparse.ArgumentParser(description="Eval probe on Qwen2-VL's real outputs")
    parser.add_argument("--checkpoint", required=True, help="Stage-2 checkpoint .pt")
    parser.add_argument("--output", default="outputs/eval/qwen_inference")
    parser.add_argument("--recall_threshold", type=float, default=TOKEN_RECALL_THRESHOLD,
                        help="Token recall threshold for labeling correct (default: 0.5)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--max_questions", type=int, default=None,
                        help="Cap number of questions (default: all)")
    parser.add_argument("--skip_inference", action="store_true",
                        help="Skip inference; load existing inference_results.json")
    args = parser.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_cache_dir = output_dir / "image_cache"
    inference_cache = output_dir / "inference_results.json"

    TOKEN_RECALL_THRESHOLD = args.recall_threshold

    # Step 1: Qwen2-VL inference + text-based scoring.
    if args.skip_inference:
        if not inference_cache.exists():
            raise FileNotFoundError(
                f"--skip_inference set but {inference_cache} not found. "
                "Run without --skip_inference first."
            )
        logger.info("Loading cached inference results from %s", inference_cache)
        with open(inference_cache) as f:
            results = json.load(f)
        logger.info("Loaded %d inference results", len(results))
    else:
        logger.info("Loading VQA-RAD from HuggingFace (test split)...")
        from datasets import load_dataset
        ds = load_dataset("flaviagiammarino/vqa-rad")
        records = list(ds["test"])
        if args.max_questions:
            records = records[:args.max_questions]
        logger.info("Using %d VQA-RAD test-split questions", len(records))

        results = _run_qwen_inference(records, image_cache_dir, args.device, dtype)

        with open(inference_cache, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Saved inference results to %s", inference_cache)

    # Step 2: Extract Qwen2-VL hidden-state features.
    features, labels = _extract_features(results, args.device, dtype)
    np.save(output_dir / "features.npy", features)
    np.save(output_dir / "labels.npy", labels)

    # Step 3: Evaluate probe.
    metrics = _eval_probe(features, labels, args.checkpoint, args.device)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Saved metrics to %s", output_dir / "metrics.json")


if __name__ == "__main__":
    main()
