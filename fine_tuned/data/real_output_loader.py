"""Real-output VQA-RAD loader for Stage 3 (single-pass).

Runs Qwen2-VL inference on VQA-RAD and captures hidden states DURING
generation — the model's real internal state at the moment of decision.

Single pass: generate answer + extract features simultaneously using
HFVLMModel.generate_and_extract(). Features are saved directly to the
FeatureStore, so the extract pipeline skips re-extraction.

Labels (standard VQA-RAD scoring):
  label=0 (correct):      token recall >= threshold (open) or exact match (yes/no)
  label=1 (hallucinated):  otherwise
"""

from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path

import numpy as np
import torch

from medvqa_probe.data.features_dataset import FeatureRecord, FeatureStore
from medvqa_probe.data.vqarad_loader import Example
from medvqa_probe.models.base_vqa_model import HFVLMModel, pool_activations
from medvqa_probe.utils.config import DataConfig, ExtractionConfig
from medvqa_probe.utils.logging import setup_logging

logger = setup_logging(name=__name__)

TOKEN_RECALL_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Scoring (standard VQA-RAD: accuracy for yes/no, token recall for open)
# ---------------------------------------------------------------------------

def _normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _is_closed_ended(gold: str) -> bool:
    return _normalize_answer(gold) in ("yes", "no")


def _token_recall(pred: str, gold: str) -> float:
    pred_tokens = _normalize_answer(pred).split()
    gold_tokens = _normalize_answer(gold).split()
    if not gold_tokens:
        return float(not pred_tokens)
    hits = sum(1 for t in gold_tokens if t in pred_tokens)
    return hits / len(gold_tokens)


def _score_answer(pred: str, gold: str) -> tuple[bool, float]:
    norm_pred = _normalize_answer(pred)
    norm_gold = _normalize_answer(gold)
    if _is_closed_ended(gold):
        is_correct = (norm_gold in norm_pred.split()) or (norm_pred == norm_gold)
        recall = 1.0 if is_correct else 0.0
    else:
        recall = _token_recall(pred, gold)
        is_correct = recall >= TOKEN_RECALL_THRESHOLD
    return is_correct, recall


def _stable_id(prefix: str, split: str, index: int) -> str:
    raw = f"{prefix}:{split}:{index}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Single-pass: generate + extract features + score + save
# ---------------------------------------------------------------------------

def load_real_outputs(
    cfg: DataConfig,
    image_cache_dir: str | None = None,
    inference_cache_dir: str | None = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
    extraction_cfg: ExtractionConfig | None = None,
) -> list[tuple[Example, int]]:
    """Run Qwen2-VL inference on VQA-RAD with generation-time feature extraction.

    Single pass: for each question, calls generate_and_extract() which
    captures hidden states DURING token generation, not post-hoc.
    Features are saved directly to FeatureStore so the extract pipeline
    can skip re-extraction (already_processed check).

    Returns (Example, label) pairs for compatibility with the extract
    pipeline's interface, but features are already saved to disk.
    """
    from datasets import load_dataset

    cache_dir = Path(inference_cache_dir or "outputs/stage3_inference_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_cache = Path(image_cache_dir or "outputs/stage3_image_cache")
    img_cache.mkdir(parents=True, exist_ok=True)

    # Check for cached results (inference already done).
    inference_cache = cache_dir / "inference_results.json"
    if inference_cache.exists():
        logger.info("Loading cached inference results from %s", inference_cache)
        with open(inference_cache) as f:
            all_results = json.load(f)
        logger.info("Loaded %d cached results (features already extracted)", len(all_results))
        return _results_to_examples(all_results)

    # Build extraction config if not provided.
    if extraction_cfg is None:
        extraction_cfg = ExtractionConfig(
            model_name_or_path="Qwen/Qwen2-VL-7B-Instruct",
            layers=[7, 14, 21],
            segments=["vision", "question", "answer"],
            pooling="mean",
            device=device,
            dtype=dtype,
        )

    # Load model once — used for both generation and feature extraction.
    logger.info("Loading HFVLMModel for single-pass generate+extract")
    vqa_model = HFVLMModel()
    vqa_model.load(extraction_cfg)

    # Set up FeatureStore to save features as we go.
    output_dir = extraction_cfg.output_dir
    store = FeatureStore(output_dir)
    logger.info("FeatureStore at %s (existing: %d)", output_dir, store.n_existing)

    # Load VQA-RAD dataset.
    logger.info("Loading VQA-RAD from HuggingFace: %s", cfg.hf_dataset_id)
    ds = load_dataset(cfg.hf_dataset_id)

    all_results = []

    for split in cfg.splits:
        if split not in ds:
            logger.warning("Split '%s' not in dataset, skipping", split)
            continue

        records = list(ds[split])
        if cfg.max_examples_per_split:
            records = records[:cfg.max_examples_per_split]
        logger.info("[%s] Processing %d questions (generate + extract)", split, len(records))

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

            example_id = _stable_id("real-output", split, i)

            # Skip if already processed.
            if store.already_processed(example_id):
                skipped += 1
                continue

            # Cache image to disk.
            img_cache_path = img_cache / f"vqarad_{split}_{i}.jpg"
            if not img_cache_path.exists():
                pil_image.convert("RGB").save(str(img_cache_path))

            try:
                image = pil_image.convert("RGB")

                # Single pass: generate answer + capture hidden states.
                answer, model_output = vqa_model.generate_and_extract(
                    image, question, max_new_tokens=64,
                )

                # Score answer.
                is_correct, recall = _score_answer(answer, gold)
                label = 0 if is_correct else 1

                # Pool activations into feature vector.
                features = pool_activations(
                    activations=model_output.activations,
                    vision_mask=model_output.vision_mask,
                    question_mask=model_output.question_mask,
                    answer_mask=model_output.answer_mask,
                    layers=extraction_cfg.layers,
                    segments=extraction_cfg.segments,
                    pooling=extraction_cfg.pooling,
                )

                # Append generation logit confidence (4 features).
                if model_output.generation_confidence is not None:
                    features = np.concatenate([features, model_output.generation_confidence])

                # Save features to store.
                store.append(FeatureRecord(
                    id=example_id,
                    dataset_name="real-outputs",
                    split=split,
                    features=features,
                    label=label,
                    label_type="hallucination",
                    corruption_type="real_incorrect" if label == 1 else None,
                ))

                # Track result for caching.
                all_results.append({
                    "image_path": str(img_cache_path),
                    "question": question,
                    "gold_answer": gold,
                    "blip_answer": answer,
                    "token_recall": round(recall, 4),
                    "label": label,
                    "split": split,
                })

                if (i + 1) % 10 == 0:
                    store.flush()
                    n_correct = sum(1 for r in all_results if r["label"] == 0)
                    logger.info(
                        "[%s] %d / %d  |  accuracy: %.1f%%  |  avg recall: %.3f  |  feat shape: %s",
                        split, i + 1, len(records),
                        100 * n_correct / len(all_results),
                        sum(r["token_recall"] for r in all_results) / len(all_results),
                        features.shape,
                    )

            except Exception as e:
                logger.warning("Error on %s record %d: %s", split, i, e)
                continue

        logger.info("[%s] Done. Skipped %d.", split, skipped)

    store.finalize()

    # Cache inference results.
    with open(inference_cache, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Cached %d inference results to %s", len(all_results), inference_cache)

    # Clean up GPU memory.
    del vqa_model
    torch.cuda.empty_cache()

    pairs = _results_to_examples(all_results)
    n0 = sum(1 for _, l in pairs if l == 0)
    n1 = sum(1 for _, l in pairs if l == 1)
    logger.info("Real-output dataset: %d correct (0) + %d hallucinated (1)", n0, n1)
    return pairs


def _results_to_examples(results: list[dict]) -> list[tuple[Example, int]]:
    """Convert inference results to (Example, label) pairs."""
    pairs = []
    split_counters: dict[str, int] = {}
    for res in results:
        split = res.get("split", "train")
        i = split_counters.get(split, 0)
        split_counters[split] = i + 1
        ex = Example(
            id=_stable_id("real-output", split, i),
            image_path=res["image_path"],
            question=res["question"],
            answer=res["blip_answer"],
            split=split,
            dataset_name="real-outputs",
            meta={
                "gold_answer": res["gold_answer"],
                "token_recall": res["token_recall"],
                "hallucination_type": "real_incorrect" if res["label"] == 1 else "none",
            },
        )
        pairs.append((ex, res["label"]))
    return pairs
