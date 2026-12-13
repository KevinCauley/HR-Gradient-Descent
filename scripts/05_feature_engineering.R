# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 05_feature_engineering.R
# Purpose: Encode and standardize model predictors
# ============================================================

# 1. Load Preprocessed Data -----------------------------------

source("scripts/04_data_preprocessing.R")

# 2. Define Model Formula -------------------------------------

model_formula <- Average_Salary ~
  Tenure_Years +
  Occupation +
  Work_Arrangement

# 3. Create Design Matrices ------------------------------------

X_train <- model.matrix(
  model_formula,
  data = train_data
)

X_test <- model.matrix(
  model_formula,
  data = test_data
)

# 4. Extract Target Variables ---------------------------------

y_train <- train_data$Average_Salary
y_test <- test_data$Average_Salary

# 5. Inspect Design Matrices -----------------------------------

dim(X_train)
dim(X_test)

colnames(X_train)

head(X_train)

# Verify consistent column encoding
stopifnot(
  identical(colnames(X_train), colnames(X_test))
)

# 6. Calculate Training Scaling Parameters ---------------------

train_means <- colMeans(
  X_train[, -1, drop = FALSE]
)

train_sds <- apply(
  X_train[, -1, drop = FALSE],
  2,
  sd
)

# Verify no zero-variance predictors
stopifnot(all(train_sds > 0))

# 7. Standardize Training Predictors ---------------------------

X_train_scaled <- X_train

X_train_scaled[, -1] <- scale(
  X_train[, -1, drop = FALSE],
  center = train_means,
  scale = train_sds
)

# 8. Standardize Testing Predictors ----------------------------

X_test_scaled <- X_test

X_test_scaled[, -1] <- scale(
  X_test[, -1, drop = FALSE],
  center = train_means,
  scale = train_sds
)

# 9. Verify Standardization ------------------------------------

round(colMeans(X_train_scaled), 6)

round(apply(X_train_scaled, 2, sd), 6)

# 10. Verify Matrix Rank ---------------------------------------

qr(X_train_scaled)$rank

ncol(X_train_scaled)

# 11. Methodology and Discussion of Results --------------------
#
# Prior to implementing batch gradient descent, the
# independent variables were transformed into a numerical
# representation suitable for matrix-based optimization.
#
# Dummy variable encoding was applied to occupation and
# work arrangement using treatment contrasts. CIS Manager
# and Hybrid served as the reference categories.
#
# Of the 11 occupational categories, 10 dummy variables
# were generated. Similarly, two dummy variables were
# generated from the three work arrangement categories.
#
# When combined with tenure and the intercept, the resulting
# design matrices contained 14 columns.
#
# The training design matrix consisted of 800 rows and
# 14 columns, while the testing design matrix consisted
# of 200 rows and 14 columns.
#
# Consistent column names and ordering were verified across
# both matrices to ensure that estimated coefficients could
# be applied to the testing dataset without discrepancies
# in variable representation.


# 12. Feature Standardization ---------------------------------
#
# Z-score standardization was applied to all independent
# variable columns, including the encoded dummy variables.
#
# The standardization process transforms each variable
# according to the following equation:
#
#   z = (x - mean) / standard deviation
#
# Means and standard deviations were calculated exclusively
# from the training dataset and subsequently applied to
# the testing dataset to prevent preprocessing leakage.
#
# Following standardization, all independent variable
# columns demonstrated a mean of approximately zero and
# a standard deviation of one.
#
# The intercept remained unchanged, with a mean of one
# and a standard deviation of zero.
#
# The dependent variable, Average_Salary, was retained
# on its original scale to allow for the interpretation
# of prediction errors in dollars.
#
# Standardization was employed to reduce differences in
# feature magnitude and potentially improve the numerical
# conditioning of the optimization problem.


# 13. Matrix Rank Assessment -----------------------------------
#
# A QR decomposition was performed to assess the rank of
# the standardized training design matrix.
#
# The matrix demonstrated a rank of 14, equivalent to
# the total number of columns.
#
# This confirms that no exact linear dependencies exist
# among the columns of the training design matrix.
#
# As such, the Mean Squared Error cost function is strictly
# convex with respect to the regression coefficients,
# allowing for a unique global minimum.


# 14. Limitations ----------------------------------------------
#
# While full column rank confirms the absence of perfect
# multicollinearity, it does not establish the absence
# of substantial correlations among independent variables.
#
# Additionally, standardizing dummy variables changes the
# interpretation of their estimated coefficients.
# Coefficients will therefore be transformed back to their
# original scale prior to interpreting occupational and
# organizational differences in employee compensation.


# 15. Subsequent Research Direction ----------------------------
#
# Both the standardized and unstandardized design matrices
# will be retained to assess the impact of feature scaling
# on gradient descent optimization.
#
# Subsequent experiments will evaluate convergence,
# numerical stability, learning rate sensitivity, and
# optimization efficiency.


stopifnot(qr(X_train_scaled)$rank == ncol(X_train_scaled),
          all(abs(colMeans(X_train_scaled[, -1, drop = FALSE])) < 1e-8),
          all(abs(apply(X_train_scaled[, -1, drop = FALSE], 2, sd) - 1) < 1e-8))
scaling_summary <- tibble(Feature = names(train_means), Original_Mean = unname(train_means), Original_SD = unname(train_sds), Scaled_Mean = unname(colMeans(X_train_scaled[, -1, drop = FALSE])), Scaled_SD = unname(apply(X_train_scaled[, -1, drop = FALSE], 2, sd)))
project_table(scaling_summary, "feature_scaling_summary", "Training Feature Standardization")
write_csv(scaling_summary, "results/feature_scaling_summary.csv")
project_plot(ggplot(scaling_summary, aes(Original_SD, reorder(Feature, Original_SD))) + geom_point(colour = "#217D87", size = 3) + scale_x_log10() + labs(title = "Feature Scale Before Standardization", subtitle = "All non-intercept columns have unit training SD after scaling", x = "Original standard deviation (log scale)", y = NULL) + project_theme, "feature_scale_comparison.png")
