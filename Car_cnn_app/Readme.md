# Car Damage Severity Classifier

I built an image classifier that looks at a photo of a car and sorts it into one of four groups: **no damage, minor, moderate or severe**. The idea is a first-pass step for an insurance claims team. Clear cases could be sent to the right reviewer faster, and a person looks at anything the model is unsure about.

**Live demo:** https://car-damage-severity-classifier-lfgknuwjkvd5z47adu8zhz.streamlit.app/

On 324 photos the model had never seen, it was exactly right 67% of the time (random guessing would get 25%) and right or one level off 96% of the time. It is good at telling damaged cars from undamaged ones and weakest at the "moderate" group. This is a portfolio project, not a tool for deciding real claims.

## What the app does

You upload a photo of a car. The app shows the predicted damage level, how confident the model is, the probability for each of the four levels, and a suggested next step (for example "send to a senior adjuster"). If the model's confidence is under 50%, it says it is not sure and asks for a person to review the photo.

After you upload a photo you can choose which model makes the prediction: my fine-tuned MobileNetV2 or the small CNN I built from scratch. That lets you see how much the two differ on the same photo. All the results in this README are for the fine-tuned model.

## Data

I used two public Kaggle datasets:

- [Car Damage Severity Dataset](https://www.kaggle.com/datasets/prajwalbhamere/car-damage-severity-dataset): 1,631 photos labelled minor, moderate or severe.
- [Car damage detection](https://www.kaggle.com/datasets/anujms/car-damage-detection): I used only its undamaged ("whole") photos, as the fourth class, "no damage".

After merging them I removed 12 exact duplicate photos (found by hashing the files, and none of them had conflicting labels). I did this before splitting, so the same photo cannot end up in both training and test.

| Class | Photos |
|---|---|
| No damage | 540 |
| Minor | 527 |
| Moderate | 535 |
| Severe | 558 |
| **Total** | **2,160** |

The classes are close to balanced, so I did not need class weights.

**Splits.** I set aside 15% of the photos as a test set (324 photos, split so each class is represented evenly) and did not touch it until the end. The other 1,836 photos were divided into 5 stratified folds. I trained on 4 of them (1,468 photos) and validated on the 5th (368 photos). I only ran this one split. I did not run all 5 folds.

**One check I did.** About a quarter of the photos in every class are black and white (24 to 27% in each), so black-and-white photos are not a shortcut for any one class.

## How I built it

1. **Preprocessing.** Every photo is resized to 224 x 224 and scaled the way MobileNetV2 expects.
2. **Augmentation (training photos only).** Small rotations (up to 15 degrees), small shifts, a little zoom, horizontal flips and mild brightness changes. I kept the zoom low on purpose, because zooming changes how big the damage looks and the labels depend on that.
3. **Transfer learning.** I started from MobileNetV2 pretrained on ImageNet. With only about 1,500 training photos, training a network from zero would not have worked well.
4. **Two-stage training.** First I trained only a new classification head with the base frozen. Then I unfroze the last 30 layers of the base and trained them at a very low learning rate (1e-5), keeping the batch normalization layers frozen.
5. **Early stopping on validation loss.** Training stopped when validation loss stopped improving, and the best epoch's weights were kept. I used validation loss and not training loss, because training loss keeps falling even when the model starts memorizing.
6. **Comparison.** I compared the final model with a frozen-base version and with a small CNN built from scratch.
7. **Test set used once.** I picked the model using validation results, then scored only that model on the test photos.

## Model comparison (validation photos, 368 images)

| Model | Accuracy | Macro F1 | Moderate recall |
|---|---|---|---|
| CNN from scratch | 0.54 | 0.54 | 0.34 |
| MobileNetV2, base frozen | 0.68 | 0.66 | 0.34 |
| **MobileNetV2, fine-tuned** | **0.70** | **0.69** | **0.53** |

The fine-tuned model also made fewer of the costly mistakes. It called 23 damaged cars "no damage", compared with 34 for the frozen model. With 368 validation photos, a single accuracy number is only accurate to about plus or minus 5 points, so the 2-point gain in accuracy is within the noise. The gains in moderate recall and in the "damaged called no damage" count are better evidence than the accuracy figure. The scratch CNN is clearly worse, which is what I expected with this little data. You can try both models in the app.

## Final result on the test photos (324 images)

| Group | Photos | Correctly identified | Precision |
|---|---|---|---|
| No damage | 81 | 93% | 0.84 |
| Minor | 79 | 72% | 0.66 |
| Moderate | 80 | 40% | 0.46 |
| Severe | 84 | 64% | 0.68 |

Overall accuracy was **67%** (218 of 324), with a 95% range of roughly 62 to 72%. Macro F1 was 0.67.

Confusion matrix (rows are the true group, columns are the prediction):

| True \ Predicted | No damage | Minor | Moderate | Severe |
|---|---|---|---|---|
| **No damage** | 75 | 3 | 3 | 0 |
| **Minor** | 10 | 57 | 9 | 3 |
| **Moderate** | 2 | 24 | 32 | 22 |
| **Severe** | 2 | 3 | 25 | 54 |

## What I found

- **Telling damaged from undamaged works well.** The "no damage" group has 93% recall, and only 14 of 243 damaged cars (about 1 in 17) were called "no damage".
- **Moderate is the hard group.** About 80% of all the model's mistakes involve it. The lines between minor, moderate and severe are fuzzy, even for people, and I think that limits how well any model can do on these labels.
- **Most mistakes are one step off.** 96% of predictions were right or one level away. Only 2 of the 324 photos were three levels off (severe called "no damage").
- **The test score is a bit below the validation score** (67% against 70%). I expected that, because the validation photos helped decide when to stop training.

## Limitations

- The final model was trained on 1,468 photos and was not retrained on the full 1,836. I evaluated on a single split and did not run all 5 folds, so I can't say how much the score moves between splits.
- Each test group has only about 80 photos, so the per-group scores could change by roughly 10 points on a different set of photos.
- The "no damage" photos come from a different dataset than the damaged ones. I checked for a colour shortcut, but I can't fully rule out that the model picks up on differences in photo style. I have not tested it on a large set of my own photos.
- The photos are public datasets of mixed quality. The model has not been tested on real insurance claim photos.
- The app assumes the photo shows a car. A photo of something else will still get a prediction.

## Run it yourself

```
pip install -r requirements.txt
streamlit run app.py
```

The two model files (`finetune_color_fold0.keras` and `scratch_cnn_fold0.keras`) have to be in the same folder as `app.py`. The training code is in the notebook.

## Files

| File | What it is |
|---|---|
| `car_damage_classifier.ipynb` | Data cleaning, splitting, training, evaluation |
| `app.py` | The Streamlit app |
| `finetune_color_fold0.keras` | The fine-tuned MobileNetV2 model (the one I report results for) |
| `scratch_cnn_fold0.keras` | The small CNN trained from scratch, for comparison |
| `requirements.txt` | Python packages for the app |

## What I would try next

- Run all 5 folds and average the models' predictions to get a spread across splits.
- Try a stronger pretrained model and larger input images, since small damage can disappear at 224 x 224.
- Add more labelled photos, and check how consistent the "moderate" labels are.
- Test on photos I take myself, and look at where the model is "looking" with Grad-CAM.

## Credits

The photos come from the two Kaggle datasets linked above. They belong to their authors, so check each dataset's page for its terms.
