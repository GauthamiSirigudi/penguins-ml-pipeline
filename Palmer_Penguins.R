# Penguin Species Classification: End-to-End ML Pipeline
# AUTHOR: GAUTHAMI SIRIGUDI
# Data: Palmer Penguins dataset (Horst, Hill & Gorman, 2020)

# Step 0. Setup

library(rpart)
library(class)
set.seed(42)
dir.create("figures", showWarnings = FALSE)


# -- Step 1. Load Data --
url <- "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
df <- read.csv(url, stringsAsFactors = TRUE)

cat("Rows:", nrow(df), "| Columns:", ncol(df), "\n")
str(df)


# -- Step 2. Explore --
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

