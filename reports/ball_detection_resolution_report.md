# Football Intelligence AI

## Ball Detection Resolution Experiment

Test dataset: 1,038 images

| Resolution | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| 640 | 0.7832 | 0.4958 | 0.5489 | 0.2541 |
| 960 | 0.7325 | 0.5781 | 0.6012 | 0.2815 |
| 1280 | 0.7192 | 0.5448 | 0.5718 | 0.2626 |

## Best Resolution: 960px

- Ball precision: 0.7325
- Ball recall: 0.5781
- Ball mAP50: 0.6012
- Ball mAP50-95: 0.2815

## Conclusion

960px produced the strongest ball detection performance among the three tested resolutions.

This is an inference optimization. No model retraining was performed.