# Research note

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: classical image processing | Option B: YOLO11n, fine-tuned |
| --- | --- | --- |
| How it works | Even out light, find shelf boards, cut out packs, name them by size, fit gaps into empty stretches | Pretrained neural network, trained further on our 7 classes |
| Where it ran | CPU | Trained on Colab T4 GPU, timed on Colab CPU |
| Images used to train or tune | No training; rules and pack sizes taken from `generate.py` | 250 |
| Images kept aside to check | 50 | the same 50 |
| Time to train | none | 2.5 minutes (30 epochs) |
| mAP@0.5 | 0.965 | 0.997 |
| AP for gaps | 0.887 | 0.976 |
| Gap count right, per shelf | 93.0% | 89.0% |
| Restock lines right (of 176) | 171 (12 extra) | 157 (19 extra) |
| Time per photo (Colab CPU) | 0.060 s | 0.112 s |
| Licence | numpy BSD, Pillow MIT-CMU | Ultralytics AGPL-3.0 |

Both were scored by the same code (`evaluate.py`), counting boxes with score 0.5 or higher for gaps and restock lines.

## 3. What I chose and why

Option A. The store needs a correct restock list, and A got more lines right, runs faster, needs no model file and has
permissive licences. B has the better mAP, so this is a trade-off. AGPL-3.0 would mean Nimbus Mart buys a commercial
licence or publishes its code.

## 4. mAP in my own words

IoU is the shared area of my box and the true box divided by their combined area; at 0.5 or more it counts as a match.
Precision is the share of my boxes that are right. Recall is the share of true objects that I found.
AP is the area under the precision-recall curve for one class, and mAP is the average over the 7 classes.

## 5. One number that shows it works

Gap count right on 93% of shelves, on 50 photos not used for training (mAP@0.5 = 0.965).

## 6. What would change on real store photos

Real photos have camera angles, packs that overlap or lean, many designs per product and no clean board at the top.
My fixed pack sizes and colour rules would likely break. I would label real photos and use a trained detector
(B, or a torchvision model with a BSD licence).

## Limits of this comparison

- The photos are synthetic, and A uses knowledge of how they are drawn.
- B's best weights were picked using the same 50 photos, so its score may be a little optimistic.
- I did not try other score thresholds or longer training for B.

## 7. Sources

- Starter pack README and `data/generate.py`
- Ultralytics documentation: https://docs.ultralytics.com
