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