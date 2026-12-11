# Paper plan

**Question.** For a digit classifier trained on clean inputs and copies at one blur level, how far does the gain extend along the same Gaussian blur family?

| Intended claim | Evidence | Role |
| --- | --- | --- |
| SVM augmentation improves accuracy at the prespecified, unseen test width of 1.2 cells. | Paired accuracy difference, image-level interval, and corrected/new errors in results/results.csv. | Primary |
| The same augmentation has a clean-image cost for this SVM. | Clean test predictions for the same two fits. | Trade-off |
| The gains at greater blur differ across the two classifiers. | All six paired conditions, especially 1.6 and 2.0. | Descriptive |
| At the widest blur, a large share of SVM decisions falls on one label. | Count predicted labels in results/predictions.csv. | Exploratory |

**Structure.** Introduce the difference between training at one width and testing beyond it. Place the question alongside earlier experiments on blurred images. Show what smoothing does to two inputs. Describe the official split, fixed training weights and parameters, and paired analysis. Report the primary contrast first, then examine the clean trade-off and the severe-blur reversal. Limit the conclusions to one fixed setting per model and post-aggregation Gaussian blur.

**Figures and tables.** Show the first two test digits across four widths and report all six evaluated widths. Use a line plot for the direction of change and a table for exact accuracies. Use prediction counts to explain what changed at the primary and strongest widths.
