# Penguin species classification in R

An end-to-end machine learning pipeline that identifies penguin species from four body measurements, comparing k-means clustering, a decision tree, and k-nearest neighbours (kNN).

## Overview

Can three penguin species be told apart using only bill, flipper, and body mass measurements? Unsupervised clustering achieved 91.5% agreement with the true species labels, while a kNN classifier achieved 99% on a held-out test set.

This project started as an assignment in the course DSC 441 (Fundamentals of Data Science) at DePaul University. This version restructures the code and fixes two data leakage problems in the original, described below.

## Data

The [Palmer Penguins dataset](https://allisonhorst.github.io/palmerpenguins/) (Horst, Hill & Gorman, 2020) has 344 penguins from three islands in the Palmer Archipelago, Antarctica:

- 3 species: Adelie, Chinstrap, Gentoo
- 4 measurements used as model features: bill length (mm), bill depth (mm), flipper length (mm), body mass (g)
- Other columns: island, sex, year (not used as features)

The script downloads the data directly, so no data file is stored in this repo.

## Approach

1. Explore: summary statistics, missing-value counts, and a bill length vs. bill depth plot
2. Clean: remove rows missing any of the 4 features, drop the `year` column, check for duplicates and outliers
3. Split and scale: 70/30 train/test split, then z-score scaling using training-set statistics only
4. Cluster: k-means on the 4 scaled features, with the species labels hidden
5. Decision tree: trained on unscaled features, size chosen by 10-fold cross-validation
6. kNN: k chosen by 5-fold cross-validation on the training set
7. Evaluate: accuracy, confusion matrices, and per-class precision and recall on the test set.

## Fixing data leakage

The test set has to stay unseen until the final evaluation. If it influences any step before that, the reported accuracy can come out higher than what the model would get on new data. The original version had two leaks:

### 1. Scaling before splitting

The original z-scored all 333 rows and then split them, so the test penguins helped set the mean and standard deviation. This version splits first, computes the mean and standard deviation from the training set only, and applies those same values to the test set. As a check, the scaled training means are exactly 0, while the test means are close to 0 but not exactly 0.

### 2. Choosing k on the test set

The original tried several values of k and kept the one with the best test accuracy, which means the test set helped pick the model. This version uses 5-fold cross-validation inside the training set to choose k, and uses the test set once, at the end.

### Why clustering is different

Clustering is exploratory and makes no predictions, so it uses all the cleaned data scaled together.

## Results

### Cleaning

- 344 rows → 342: dropped 2 rows missing all four measurements. Kept 9 rows that were missing only `sex`, since sex is not a model feature. The original version dropped these 9 rows as well, losing usable data.
- 0 duplicate rows, 0 outliers by the 1.5 x IQR rule
- Train/test split: 239 / 103

![Bill length vs bill depth by species](figures/01_bill_length_vs_depth.png)

Gentoo has shallow bills, and bill length separates Adelie (short) from Chinstrap (long).

### Clustering (k-means)

| Cluster | Adelie | Chinstrap | Gentoo |
|---|---|---|---|
| 1 | 127 | 5 | 0 |
| 2 | 24 | 63 | 0 |
| 3 | 0 | 0 | 123 |

Without seeing the labels, k-means put 313 of 342 penguins (91.5%) in the cluster matching their species. Gentoo was fully separated. The main overlap was 24 Adelie grouped with Chinstrap: the two species are similar in body mass, flipper length, and bill depth, and k-means weighs all four measurements equally.

The elbow plot was ambiguous between k = 2 and k = 3. I chose k = 3 because there are three known species.

### Decision tree

![Decision tree](figures/03_decision_tree.png)

The tree uses only two measurements:

- Flipper length ≥ 206.5 mm → Gentoo
- Otherwise, bill length < 44.65 mm → Adelie, else Chinstrap

Cross-validation kept both splits, so pruning removed nothing. Test accuracy: 93.2% (96 of 103).

### kNN

5-fold cross-validation accuracy was 0.987 for every k from 3 to 9, dropping slightly at k = 1 (0.983) and k = 15 (0.979). The choice of k barely matters on this data. k = 3 was selected as the first of the tied values.

Test accuracy: 99.0% (102 of 103). The one error was a Chinstrap predicted as Adelie.

### Per-class comparison

| Species | Tree precision | Tree recall | kNN precision | kNN recall |
|---|---|---|---|---|
| Adelie | 0.941 | 0.980 | 0.980 | 1.000 |
| Chinstrap | 0.944 | 0.773 | 1.000 | 0.955 |
| Gentoo | 0.912 | 0.969 | 1.000 | 1.000 |

![Recall by species](figures/05_recall_by_species.png)

The tree's 93.2% overall accuracy hides a weak class: it found only 17 of 22 Chinstrap penguins. Chinstrap is the smallest group in the test set, so those misses barely move the overall number. kNN, which compares penguins on all four measurements at once, found 21 of 22.

## Key takeaways

- Leakage can be easy to miss. Both fixes changed only a few lines, and in this case the accuracy stayed about the same, but without them the test score couldn't be trusted.
- Overall accuracy can mask class-specific weaknesses. Per-class recall revealed classification challenges for the Chinstrap species that were not apparent in the overall 93% accuracy.
- Statistical methods do not always provide definitive answers. An ambiguous elbow plot demonstrated the importance of incorporating domain knowledge.
- After the leakage fixes, kNN still reached 99%, so the result held up.

## Limitations

- The test set is small (103 penguins), so each penguin is worth about 1% accuracy.
- Results come from one random train/test split. A different split would give slightly different numbers.
- During kNN cross-validation, features were scaled once using the full training set rather than re-scaled inside each fold. The effect is very small here, but a fully strict version would scale inside each fold.
- Palmer Penguins is a small, well-separated dataset, so high accuracy is expected. The scores matter less than the method used to get them.

## How to run

Requirements: R (built with 4.6.2) and the `rpart` and `class` packages.

```r
install.packages(c("rpart", "class"))
```

1. Clone or download this repository.
2. Open `penguins-ml-pipeline.Rproj` in RStudio.
3. Open `Palmer_Penguins.R` and click Source.

The data downloads automatically, figures are saved to `figures/`, and a random seed of 42 makes the results reproducible.

## Repository contents

```
Palmer_Penguins.R            full pipeline
figures/
  01_bill_length_vs_depth.png
  02_elbow_plot.png
  03_decision_tree.png
  04_knn_cv.png
  05_recall_by_species.png
penguins-ml-pipeline.Rproj   RStudio project file
.gitignore                   files Git should not track
```