# HeatHome roof model card

## What the model does

The HeatHome roof model looks at the center of a small aerial image of one mobile home (the center 24 by 24 pixels, about 14 by 14 meters) and sorts the roof into one of three classes: bright, medium or dark. Dark roofs absorb more sunlight, so they raise a home's heat risk score.

## Model

ResNet-18, first trained on ImageNet photos, then fine-tuned on hand-labeled roof images from mobile home parks in Maricopa County, Arizona. Training uses AdamW (learning rate 0.0003), 12 epochs, class weights, and random flips and 90 degree rotations. Brightness and color are not randomly changed during training, because brightness is the signal the model must learn.

## Data

USDA NAIP aerial imagery (red, green, blue, about 0.6 m per pixel) from Microsoft Planetary Computer. Home outlines come from OpenStreetMap. The 300 training labels were made by Claude, an AI assistant, looking at each image with a red box around the center home. The homes were sampled evenly across five levels of measured roof brightness from 38 parks. Six were marked unclear, leaving 149 bright, 121 medium and 24 dark. A person then labeled 60 of the same images without seeing the AI's answers, to measure agreement. Labeled data are not published, because they point to individual homes.

## How it was tested

The data are split by park. Every home in a test park is unseen during training. The model is compared with a simple brightness rule using accuracy, macro F1 and recall for dark roofs. A second labeler labels a sample of the same images, and agreement is measured with Cohen's kappa. In notebook 3 (5-fold cross-validation by park on 294 labeled homes, averaged over 3 seeds), the color model found 97.2 percent of dark roofs with 76.8 percent overall accuracy. Adding near-infrared gave 79.4 percent accuracy and 88.9 percent dark roof recall, and the fusion model with home layout features gave 79.9 percent and 90.3 percent. The color model was kept, because it was chosen by dark roof recall plus macro F1. A brightness rule found 66.7 percent of dark roofs with 84.4 percent overall accuracy. The model is better at finding dark roofs and worse at telling bright from medium roofs. By park income group (ACS 2020 to 2024 tract median income), accuracy was 85.2, 83.0 and 78.7 percent for lower, middle and higher income parks, and no dark roof was left out of the conformal set in any group.

## When the model is unsure

HeatHome uses split conformal prediction with a 90 percent coverage target. For each home it gives the set of classes that should contain the true class 90 percent of the time. If the set has more than one class, the home is flagged for a person to review. In cross-validation, coverage was 91.2 percent, the model answered 74 percent of homes at 88.1 percent accuracy, and every dark roof was inside its set. (The first version used a fixed 0.7 probability cut-off.)

## Where it has not been tested

The model was trained only on Maricopa County, Arizona labels. It was run, without new labels, in Pima County, Arizona and Harris County, Texas, where its roof accuracy is unknown. In Harris County, roof brightness did not track surface temperature and green space did, so the score's weights likely need to change by climate. It has not been tested in other states, on other imagery, on homes outside mapped parks, or on roofs with new white cool roof coatings. Results may be worse there.

## Intended use

Helping public health departments, cities, utilities and nonprofits decide which mobile homes to visit first for cooling assistance, such as air conditioner repair, roof coatings or shade. A person always confirms each home's situation before any help is given.

## Uses that are not allowed

Insurance, lending, rent, eviction, code enforcement, policing or any decision that could harm residents. Home-level results must not be published.

## Privacy

The model sees roofs only. The imagery cannot show people, faces, license plates or anything inside a home. No names, addresses or personal records are used.
