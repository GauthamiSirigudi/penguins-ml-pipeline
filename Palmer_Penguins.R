# Penguin Species Classification: End-to-End ML Pipeline
# AUTHOR: GAUTHAMI SIRIGUDI
# Data: Palmer Penguins dataset (Horst, Hill & Gorman, 2020)

# Step 0. Setup

library(rpart)
library(class)
set.seed(42)
dir.create("figures", showWarnings = FALSE)


# ---- Step 1. Load Data ----
url <- "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
df <- read.csv(url, stringsAsFactors = TRUE)

cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n")
str(df)


# ---- Step 2. Explore ----
num_cols <- c("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")
summary(df)
table(df$species)
colSums(is.na(df))

png("figures/01_bill_length_vs_depth.png", width = 800, height = 600)
plot(df$bill_length_mm, df$bill_depth_mm,
     col = df$species, pch = 19,
     xlab = "Bill length (mm)", ylab = "Bill depth (mm)",
     main = "Bill length vs bill depth by species")
legend("topright", legend = levels(df$species),
       col = 1:3, pch = 19)
dev.off()


# ---- Step 3. Clean ----
df_clean <- df[complete.cases(df[, num_cols]), ]
df_clean$year <- NULL

cat("Rows before:", nrow(df), "| Rows after:", nrow(df_clean), "\n")
cat("Duplicate rows:", sum(duplicated(df_clean)), "\n")

for (col in num_cols) {
  q <- quantile(df_clean[[col]], c(0.25, 0.75))
  iqr <- q[2] - q[1]
  low <- q[1] - 1.5 * iqr
  high <- q[2] + 1.5 * iqr
  n_out <- sum(df_clean[[col]] < low | df_clean[[col]] > high)
  cat(col, "outliers:", n_out, "\n")
}


# ---- Step 4. Split and scale ----
n <- nrow(df_clean)
set.seed(42)
train_idx <- sample(1:n, size = round(0.7 * n))
train <- df_clean[train_idx, ]
test <- df_clean[-train_idx, ]

train_means <- colMeans(train[, num_cols])
train_sds <- apply(train[, num_cols], 2, sd)

train_scaled <- train
test_scaled <- test
train_scaled[, num_cols] <- scale(train[, num_cols], center = train_means, scale = train_sds)
test_scaled[, num_cols] <- scale(test[, num_cols], center = train_means, scale = train_sds)

cat("Train rows:", nrow(train), "| Test rows:", nrow(test), "\n")
round(colMeans(train_scaled[, num_cols]), 3)
round(colMeans(test_scaled[, num_cols]), 3)


# ---- Step 5. Clustering ----
X_all <- scale(df_clean[, num_cols])

set.seed(42)
wss <- sapply(1:8, function(k) kmeans(X_all, centers = k, nstart = 25)$tot.withinss)

png("figures/02_elbow_plot.png", width = 800, height = 600)
plot(1:8, wss, type = "b", pch = 19,
     xlab = "Number of clusters (k)", ylab = "Within-cluster sum of squares",
     main = "Elbow method for choosing k")
dev.off()

set.seed(42)
km <- kmeans(X_all, centers = 3, nstart = 25)
table(Cluster = km$cluster, Species = df_clean$species)


# ---- Step 6. Classification: (a). Decision Tree ----
tree_formula <- species ~ bill_length_mm + bill_depth_mm + flipper_length_mm + body_mass_g

set.seed(42)
tree <- rpart(tree_formula, data = train, method = "class")
printcp(tree)

best_cp <- tree$cptable[which.min(tree$cptable[, "xerror"]), "CP"]
tree_pruned <- prune(tree, cp = best_cp)

png("figures/03_decision_tree.png", width = 900, height = 700)
plot(tree_pruned, uniform = TRUE, margin = 0.1, main = "Pruned decision tree")
text(tree_pruned, use.n = TRUE, cex = 0.8)
dev.off()

tree_pred <- predict(tree_pruned, test, type = "class")
tree_acc <- mean(tree_pred == test$species)
cat("Decision tree test accuracy:", round(tree_acc, 3), "\n")
table(Predicted = tree_pred, Actual = test$species)


# ---- Step 6. Classification: (b). kNN with cross-validated k ----
k_values <- c(1, 3, 5, 7, 9, 11, 15)
n_folds <- 5

set.seed(42)
folds <- sample(rep(1:n_folds, length.out = nrow(train_scaled)))

cv_acc <- numeric(length(k_values))
for (i in seq_along(k_values)) {
  fold_acc <- numeric(n_folds)
  for (f in 1:n_folds) {
    fit_rows <- train_scaled[folds != f, ]
    val_rows <- train_scaled[folds == f, ]
    pred <- knn(fit_rows[, num_cols], val_rows[, num_cols],
                fit_rows$species, k = k_values[i])
    fold_acc[f] <- mean(pred == val_rows$species)
  }
  cv_acc[i] <- mean(fold_acc)
}

print(data.frame(k = k_values, cv_accuracy = round(cv_acc, 3)))
best_k <- k_values[which.max(cv_acc)]
cat("Best k from cross-validation:", best_k, "\n")

png("figures/04_knn_cv.png", width = 800, height = 600)
plot(k_values, cv_acc, type = "b", pch = 19,
     xlab = "k (number of neighbours)", ylab = "5-fold CV accuracy (training data)",
     main = "Choosing k with cross-validation")
dev.off()

set.seed(42)
knn_pred <- knn(train_scaled[, num_cols], test_scaled[, num_cols],
                 train_scaled$species, k = best_k)
knn_acc <- mean(knn_pred == test_scaled$species)
cat("kNN test accuracy:", round(knn_acc, 3), "\n")
table(Predicted = knn_pred, Actual = test_scaled$species)


# ---- Step 7. Evaluation ----
per_class <- function(pred, actual) {
  classes <- levels(actual)
  precision <- sapply(classes, function(cl) sum(pred == cl & actual == cl) / sum(pred == cl))
  recall <- sapply(classes, function(cl) sum(pred == cl & actual == cl) / sum(actual == cl))
  data.frame(species = classes, precision = round(precision, 3), recall = round(recall, 3))
}

tree_eval <- per_class(tree_pred, test$species)
knn_eval <- per_class(knn_pred, test_scaled$species)
cat("Decision tree:\n"); print(tree_eval)
cat("kNN:\n"); print(knn_eval)

recall_mat <- rbind(Tree = tree_eval$recall, kNN = knn_eval$recall)
colnames(recall_mat) <- tree_eval$species

png("figures/05_recall_by_species.png", width = 800, height = 600)
barplot(recall_mat, beside = TRUE, ylim = c(0, 1.2),
        legend.text = TRUE, args.legend = list(x = "topright"),
        ylab = "Recall", main = "Recall by species: decision tree vs kNN")
dev.off()