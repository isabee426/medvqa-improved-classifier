todos:
corruption image comparison - visualization side by side
baselines - 2 is good
prompts - both probes
experiment setting - details 
GRPO 
https://arxiv.org/pdf/2503.20783
https://arxiv.org/pdf/2507.18071
https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py 
notion - hchen403@ucsc.edu

Closed correct (n=386): mean=0.260 median=0.217
Closed halluc  (n=116): mean=0.339 median=0.275
Open correct   (n=132): mean=0.461 median=0.479
Open halluc    (n=268): mean=0.631 median=0.667

Closed halluc caught (>0.5): 26/116 (22.4%)
Closed halluc missed (<0.2): 24/116 (20.7%)


faithscan
INFO:__main__:test samples: 451
INFO:__main__:test hallucinated: 33/451
INFO:__main__:
=== Evaluation Results (test) ===
INFO:__main__:  auroc: 0.8998
INFO:__main__:  auprc: 0.4597
INFO:__main__:  accuracy: 0.9335
INFO:__main__:  f1: 0.3182
INFO:__main__:  precision: 0.6364
INFO:__main__:  recall: 0.2121
INFO:__main__:  best_f1: 0.4643
INFO:__main__:  best_threshold: 0.1500
INFO:__main__:Predictions saved to outputs/faithscan_predictions.jsonl


halp
=== Training probe on: vision_pooled ===
INFO:__main__:  Feature dim: 3584
INFO:__main__:  Epoch 10/50 | Loss: 0.6793 | Val AUROC: 0.5878
INFO:__main__:  Epoch 20/50 | Loss: 0.6659 | Val AUROC: 0.5504
INFO:__main__:  Epoch 30/50 | Loss: 0.6441 | Val AUROC: 0.5886
INFO:__main__:  Epoch 40/50 | Loss: 0.6631 | Val AUROC: 0.5612
INFO:__main__:  Epoch 50/50 | Loss: 0.6584 | Val AUROC: 0.5987
INFO:__main__:  Saved probe to checkpoints/probes/probe_vision_pooled.pt
INFO:__main__:  Results:
INFO:__main__:    auroc: 0.5998
INFO:__main__:    auprc: 0.5451
INFO:__main__:    accuracy: 0.5850
INFO:__main__:    f1: 0.4772
INFO:__main__:    precision: 0.5397
INFO:__main__:    recall: 0.4277
INFO:__main__:    best_f1: 0.6248
INFO:__main__:    best_threshold: 0.2000
INFO:__main__:
=== Training probe on: decoder_query_token ===
INFO:__main__:  Feature dim: 10752
INFO:__main__:  Epoch 10/50 | Loss: 0.3651 | Val AUROC: 0.8372
INFO:__main__:  Epoch 20/50 | Loss: 0.2500 | Val AUROC: 0.8135
INFO:__main__:  Epoch 30/50 | Loss: 0.1394 | Val AUROC: 0.8412
INFO:__main__:  Epoch 40/50 | Loss: 0.0722 | Val AUROC: 0.8427
INFO:__main__:  Epoch 50/50 | Loss: 0.0605 | Val AUROC: 0.8444
INFO:__main__:  Saved probe to checkpoints/probes/probe_decoder_query_token.pt
INFO:__main__:  Results:
INFO:__main__:    auroc: 0.8564
INFO:__main__:    auprc: 0.8223
INFO:__main__:    accuracy: 0.7799
INFO:__main__:    f1: 0.7762
INFO:__main__:    precision: 0.7062
INFO:__main__:    recall: 0.8616
INFO:__main__:    best_f1: 0.7781
INFO:__main__:    best_threshold: 0.6000
INFO:__main__:
=== Training probe on: decoder_vision_tokens ===
INFO:__main__:  Feature dim: 10752
INFO:__main__:  Epoch 10/50 | Loss: 0.6616 | Val AUROC: 0.5574
INFO:__main__:  Epoch 20/50 | Loss: 0.6524 | Val AUROC: 0.5817
INFO:__main__:  Epoch 30/50 | Loss: 0.6435 | Val AUROC: 0.5450
INFO:__main__:  Epoch 40/50 | Loss: 0.6171 | Val AUROC: 0.5610
INFO:__main__:  Epoch 50/50 | Loss: 0.6194 | Val AUROC: 0.5454
INFO:__main__:  Saved probe to checkpoints/probes/probe_decoder_vision_tokens.pt
INFO:__main__:  Results:
INFO:__main__:    auroc: 0.5817
INFO:__main__:    auprc: 0.5143
INFO:__main__:    accuracy: 0.5627
INFO:__main__:    f1: 0.5257
INFO:__main__:    precision: 0.5058
INFO:__main__:    recall: 0.5472
INFO:__main__:    best_f1: 0.6151
INFO:__main__:    best_threshold: 0.1500
INFO:__main__:
=== Training probe on: all_concatenated ===
INFO:__main__:  Feature dim: 25088
INFO:__main__:  Epoch 10/50 | Loss: 0.4607 | Val AUROC: 0.8501
INFO:__main__:  Epoch 20/50 | Loss: 0.3491 | Val AUROC: 0.8290
INFO:__main__:  Epoch 30/50 | Loss: 0.2763 | Val AUROC: 0.8254
INFO:__main__:  Epoch 40/50 | Loss: 0.2398 | Val AUROC: 0.7884
INFO:__main__:  Epoch 50/50 | Loss: 0.2196 | Val AUROC: 0.7974
INFO:__main__:  Saved probe to checkpoints/probes/probe_all_concatenated.pt
INFO:__main__:  Results:
INFO:__main__:    auroc: 0.8511
INFO:__main__:    auprc: 0.7874
INFO:__main__:    accuracy: 0.7911
INFO:__main__:    f1: 0.7492
INFO:__main__:    precision: 0.8000
INFO:__main__:    recall: 0.7044
INFO:__main__:    best_f1: 0.7492
INFO:__main__:    best_threshold: 0.5000
INFO:__main__:
=== Summary ===
INFO:__main__:  vision_pooled: AUROC=0.5998, F1=0.6248
INFO:__main__:  decoder_query_token: AUROC=0.8564, F1=0.7781
INFO:__main__:  decoder_vision_tokens: AUROC=0.5817, F1=0.6151
INFO:__main__:  all_concatenated: AUROC=0.8511, F1=0.7492
INFO:__main__:Test samples: 451
INFO:__main__:Test hallucinated: 212/451
INFO:__main__:
=== vision_pooled (test) ===
INFO:__main__:  auroc: 0.5214
INFO:__main__:  auprc: 0.4813
INFO:__main__:  accuracy: 0.5100
INFO:__main__:  f1: 0.4075
INFO:__main__:  precision: 0.4720
INFO:__main__:  recall: 0.3585
INFO:__main__:  best_f1: 0.6424
INFO:__main__:  best_threshold: 0.1000
INFO:__main__:
=== decoder_query_token (test) ===
INFO:__main__:  auroc: 0.8099
INFO:__main__:  auprc: 0.8058
INFO:__main__:  accuracy: 0.7228
INFO:__main__:  f1: 0.7153
INFO:__main__:  precision: 0.6916
INFO:__main__:  recall: 0.7406
INFO:__main__:  best_f1: 0.7206
INFO:__main__:  best_threshold: 0.8000
INFO:__main__:
=== decoder_vision_tokens (test) ===
INFO:__main__:  auroc: 0.5163
INFO:__main__:  auprc: 0.4747
INFO:__main__:  accuracy: 0.5455
INFO:__main__:  f1: 0.4888
INFO:__main__:  precision: 0.5185
INFO:__main__:  recall: 0.4623
INFO:__main__:  best_f1: 0.6424
INFO:__main__:  best_threshold: 0.1500
INFO:__main__:
=== all_concatenated (test) ===
INFO:__main__:  auroc: 0.8162
INFO:__main__:  auprc: 0.8202
INFO:__main__:  accuracy: 0.7627
INFO:__main__:  f1: 0.7100
INFO:__main__:  precision: 0.8344
INFO:__main__:  recall: 0.6179
INFO:__main__:  best_f1: 0.7470
INFO:__main__:  best_threshold: 0.2500
INFO:__main__:
=== Summary (test) ===
INFO:__main__:  vision_pooled: AUROC=0.5214, Best F1=0.6424
INFO:__main__:  decoder_query_token: AUROC=0.8099, Best F1=0.7206
INFO:__main__:  decoder_vision_tokens: AUROC=0.5163, Best F1=0.6424
INFO:__main__:  all_concatenated: AUROC=0.8162, Best F1=0.7470
INFO:__main__:Predictions saved to outputs/halp_predictions.jsonl