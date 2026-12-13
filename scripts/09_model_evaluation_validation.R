# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 09_model_evaluation_validation.R
# Purpose: Evaluate numerical agreement, predictive performance,
#          generalizability, and residual characteristics.
# ============================================================


# 1. Load Libraries -------------------------------------------

suppressPackageStartupMessages({
  library(tidyverse)
  library(scales)
  library(gt)
})


# 2. Initialize Analytical Environment ------------------------

# Reproduce the established analytical environment without
# unnecessarily rendering animations.

options(hr.animations = FALSE)

source("scripts/08_optimization_refinement.R")

dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("figures", showWarnings = FALSE, recursive = TRUE)

options(pillar.sigfig = 6)


# 3. Research Objectives --------------------------------------
#
# The preceding analyses established the numerical stability
# and computational efficiency of batch gradient descent.
# However, computational convergence alone does not establish
# predictive accuracy or model generalizability.
#
# The objectives of this analysis are to:
#
# 1. Evaluate coefficient agreement between gradient descent
#    and ordinary least squares (OLS).
#
# 2. Assess predictive performance using training and held-out
#    testing observations.
#
# 3. Determine whether computational optimization introduces
#    meaningful differences in predictive accuracy.
#
# 4. Examine residual distributions and systematic patterns
#    in prediction errors.
#
# 5. Evaluate preliminary evidence of model generalizability.
#
# The testing partition is reserved exclusively for evaluation
# and is not used to estimate coefficients, select learning
# rates, or determine convergence thresholds.


# 4. Research Hypotheses and Evaluation Criteria ---------------
#
# H1: Fully converged gradient descent will produce coefficient
# estimates comparable to ordinary least squares regression.
#
# H2: Fully converged gradient descent and OLS will demonstrate
# comparable predictive performance on testing observations.
#
# H3: The theoretically optimized configuration will preserve
# comparable predictive performance while substantially
# reducing computational requirements.
#
# H4: Training and testing prediction errors will demonstrate
# comparable magnitudes, providing preliminary evidence of
# generalizability within the synthetic dataset.
#
# The following operational thresholds are established before
# calculating held-out performance. These are descriptive
# research criteria rather than formal statistical tests or
# externally established compensation accuracy standards.

coefficient_tolerance <- 1e-4
predictive_tolerance_pct <- 0.1
optimization_tolerance_pct <- 1
generalization_tolerance_pct <- 10
iteration_reduction_threshold_pct <- 90

evaluation_parameters <- tibble(
  Parameter = c(
    "Relative coefficient tolerance",
    "Fully converged predictive tolerance (%)",
    "Optimized predictive tolerance (%)",
    "Generalization tolerance (%)",
    "Minimum iteration reduction (%)"
  ),
  Value = c(
    coefficient_tolerance,
    predictive_tolerance_pct,
    optimization_tolerance_pct,
    generalization_tolerance_pct,
    iteration_reduction_threshold_pct
  )
)

print(evaluation_parameters, n = Inf, width = Inf)


# 5. Validate Evaluation Inputs -------------------------------

# 5A. Reconstruct and Validate Employee Metadata --------------
#
# Employee identifiers and departments were intentionally
# excluded from the predictive model during feature selection.
#
# Original employee metadata is reconstructed using the
# established partition indices for identification and
# residual analysis only.
#
# These variables are not introduced into the design matrices
# or used to estimate regression coefficients.

metadata_columns <- c(
  "Employee_ID",
  "Department",
  "Average_Salary",
  "Tenure_Years",
  "Occupation",
  "Work_Arrangement"
)

stopifnot(
  all(metadata_columns %in% names(hr_data)),
  nrow(hr_data) == nrow(model_data),
  !anyNA(hr_data$Employee_ID),
  anyDuplicated(hr_data$Employee_ID) == 0,
  !anyNA(c(train_index, test_index)),
  anyDuplicated(c(train_index, test_index)) == 0,
  length(train_index) == nrow(train_data),
  length(test_index) == nrow(test_data),
  setequal(
    c(train_index, test_index),
    seq_len(nrow(hr_data))
  )
)

train_metadata <- hr_data[train_index, ] %>%
  select(all_of(metadata_columns))

test_metadata <- hr_data[test_index, ] %>%
  select(all_of(metadata_columns))

# Verify that metadata and modeling observations retain
# identical ordering across all modeling variables.

validate_metadata_alignment <- function(metadata, modeling_data) {
  
  nrow(metadata) == nrow(modeling_data) &&
    
    identical(
      as.numeric(metadata$Average_Salary),
      as.numeric(modeling_data$Average_Salary)
    ) &&
    
    identical(
      as.numeric(metadata$Tenure_Years),
      as.numeric(modeling_data$Tenure_Years)
    ) &&
    
    identical(
      as.character(metadata$Occupation),
      as.character(modeling_data$Occupation)
    ) &&
    
    identical(
      as.character(metadata$Work_Arrangement),
      as.character(modeling_data$Work_Arrangement)
    )
}

metadata_validation <- tibble(
  Validation = c(
    "Required metadata available",
    "Training metadata dimensions",
    "Testing metadata dimensions",
    "Training metadata alignment",
    "Testing metadata alignment",
    "Unique training employee identifiers",
    "Unique testing employee identifiers",
    "Independent employee partitions",
    "Complete employee coverage"
  ),
  Passed = c(
    all(metadata_columns %in% names(hr_data)),
    nrow(train_metadata) == nrow(train_data),
    nrow(test_metadata) == nrow(test_data),
    validate_metadata_alignment(
      train_metadata,
      train_data
    ),
    validate_metadata_alignment(
      test_metadata,
      test_data
    ),
    !anyNA(train_metadata$Employee_ID) &&
      anyDuplicated(train_metadata$Employee_ID) == 0,
    !anyNA(test_metadata$Employee_ID) &&
      anyDuplicated(test_metadata$Employee_ID) == 0,
    length(intersect(
      train_metadata$Employee_ID,
      test_metadata$Employee_ID
    )) == 0,
    setequal(
      c(
        train_metadata$Employee_ID,
        test_metadata$Employee_ID
      ),
      hr_data$Employee_ID
    )
  )
)

print(metadata_validation, n = Inf, width = Inf)

stopifnot(all(metadata_validation$Passed))

readr::write_csv(
  metadata_validation,
  "results/evaluation_metadata_validation.csv"
)

cat("\nEmployee metadata successfully reconstructed.\n")

required_objects <- c(
  "X_train_scaled",
  "X_test_scaled",
  "X_train",
  "X_test",
  "y_train",
  "y_test",
  "train_means",
  "train_sds",
  "train_data",
  "test_data",
  "optimization_models",
  "optimization_summary",
  "ols_mse"
)

missing_objects <- required_objects[
  !vapply(
    required_objects,
    exists,
    logical(1),
    inherits = TRUE
  )
]

if (length(missing_objects) > 0) {
  stop(
    "Missing required objects: ",
    paste(missing_objects, collapse = ", ")
  )
}

expected_configurations <- c(
  "Original Baseline",
  "Experimental Baseline",
  "Experimental Optimized",
  "Theoretical Baseline",
  "Theoretical Optimized"
)

input_validation <- tibble(
  Validation = c(
    "Training observation count",
    "Testing observation count",
    "Training target alignment",
    "Testing target alignment",
    "Consistent feature encoding",
    "Full-rank training matrix",
    "Finite training predictors",
    "Finite testing predictors",
    "Finite target variables",
    "Independent employee partitions",
    "Training target ordering",
    "Testing target ordering",
    "Expected model configurations",
    "Training scaling parameters valid",
    "Testing scaling reproduced"
  ),
  Passed = c(
    nrow(X_train_scaled) == 800,
    nrow(X_test_scaled) == 200,
    nrow(X_train_scaled) == length(y_train),
    nrow(X_test_scaled) == length(y_test),
    identical(
      colnames(X_train_scaled),
      colnames(X_test_scaled)
    ),
    qr(X_train_scaled)$rank == ncol(X_train_scaled),
    all(is.finite(X_train_scaled)),
    all(is.finite(X_test_scaled)),
    all(is.finite(c(y_train, y_test))),
    length(intersect(
      train_metadata$Employee_ID,
      test_metadata$Employee_ID
    )) == 0,
    isTRUE(all.equal(
      as.numeric(y_train),
      as.numeric(train_data$Average_Salary)
    )),
    isTRUE(all.equal(
      as.numeric(y_test),
      as.numeric(test_data$Average_Salary)
    )),
    all(expected_configurations %in%
          names(optimization_models)),
    all(is.finite(train_sds) & train_sds > 0),
    isTRUE(all.equal(
      as.numeric(X_test_scaled[, -1]),
      as.numeric(scale(
        X_test[, -1, drop = FALSE],
        center = train_means,
        scale = train_sds
      )),
      tolerance = 1e-10
    ))
  )
)

print(input_validation, n = Inf, width = Inf)

stopifnot(all(input_validation$Passed))

cat("\nAll model evaluation inputs passed validation.\n")


# 6. Establish Ordinary Least Squares Benchmark ---------------
#
# OLS provides the analytical least-squares benchmark against
# which iterative gradient descent estimates can be evaluated.
#
# Both methods use identical standardized predictors and
# training observations. Consequently, differences in their
# coefficients reflect numerical optimization rather than
# differences in model specification.
#
# QR-based least squares is used to avoid explicitly inverting
# the cross-product matrix.

evaluation_ols <- lm.fit(
  x = X_train_scaled,
  y = y_train
)

ols_coefficients <- setNames(
  as.numeric(evaluation_ols$coefficients),
  colnames(X_train_scaled)
)

stopifnot(
  evaluation_ols$rank == ncol(X_train_scaled),
  all(is.finite(ols_coefficients))
)

ols_training_predictions <- drop(
  X_train_scaled %*% ols_coefficients
)

evaluation_ols_mse <- mean(
  (y_train - ols_training_predictions)^2
)

stopifnot(
  isTRUE(all.equal(
    evaluation_ols_mse,
    ols_mse,
    tolerance = 1e-8
  ))
)

ols_benchmark_summary <- tibble(
  Model = "Ordinary Least Squares",
  Observations = nrow(X_train_scaled),
  Parameters = length(ols_coefficients),
  Matrix_Rank = evaluation_ols$rank,
  Training_MSE = evaluation_ols_mse,
  Training_RMSE = sqrt(evaluation_ols_mse)
)

print(ols_benchmark_summary, width = Inf)


# 7. Establish Model Evaluation Configurations ----------------
#
# All five gradient descent configurations are retained to
# distinguish learning rate effects from early stopping.
#
# A mean-salary benchmark is also included. Its prediction is
# calculated exclusively from the training response variable.
# This provides a reference for assessing predictive value.

mean_benchmark_coefficients <- setNames(
  rep(0, ncol(X_train_scaled)),
  colnames(X_train_scaled)
)

mean_benchmark_coefficients["(Intercept)"] <- mean(y_train)

extract_evaluation_coefficients <- function(model) {
  
  coefficients <- model$coefficients
  
  stopifnot(
    length(coefficients) == ncol(X_train_scaled),
    all(is.finite(coefficients))
  )
  
  if (!is.null(names(coefficients))) {
    
    stopifnot(
      setequal(
        names(coefficients),
        colnames(X_train_scaled)
      )
    )
    
    coefficients <- coefficients[
      colnames(X_train_scaled)
    ]
  }
  
  setNames(
    as.numeric(coefficients),
    colnames(X_train_scaled)
  )
}

evaluation_coefficients <- c(
  list(
    "Mean Salary Benchmark" = mean_benchmark_coefficients,
    "Ordinary Least Squares" = ols_coefficients
  ),
  lapply(
    optimization_models[expected_configurations],
    extract_evaluation_coefficients
  )
)

evaluation_model_order <- names(evaluation_coefficients)

evaluation_model_summary <- tibble(
  Model = evaluation_model_order,
  Parameters = vapply(
    evaluation_coefficients,
    length,
    integer(1)
  ),
  Coefficients_Valid = vapply(
    evaluation_coefficients,
    function(x) all(is.finite(x)),
    logical(1)
  )
)

print(evaluation_model_summary, n = Inf, width = Inf)

stopifnot(all(evaluation_model_summary$Coefficients_Valid))


# 8. Compare Regression Coefficients --------------------------
#
# Coefficient agreement is assessed using absolute differences
# and the relative Euclidean norm of the coefficient error.
#
# Agreement in objective function values does not necessarily
# imply identical coefficient estimates, particularly when
# optimization terminates before reaching the exact minimum.


# 8A. Standardized Coefficient Comparison ---------------------

coefficient_comparison <- purrr::imap_dfr(
  evaluation_coefficients[expected_configurations],
  function(coefficients, model_name) {
    
    tibble(
      Model = model_name,
      Feature = names(ols_coefficients),
      OLS_Coefficient = as.numeric(ols_coefficients),
      GD_Coefficient = as.numeric(coefficients),
      Difference = GD_Coefficient - OLS_Coefficient,
      Absolute_Difference = abs(Difference)
    )
  }
)

coefficient_agreement <- coefficient_comparison %>%
  group_by(Model) %>%
  summarize(
    Parameters = n(),
    Mean_Absolute_Difference = mean(Absolute_Difference),
    Maximum_Absolute_Difference = max(Absolute_Difference),
    Coefficient_RMSE = sqrt(mean(Difference^2)),
    Relative_L2_Error = sqrt(sum(Difference^2)) /
      sqrt(sum(OLS_Coefficient^2)),
    Coefficient_Correlation = cor(
      OLS_Coefficient,
      GD_Coefficient
    ),
    .groups = "drop"
  ) %>%
  mutate(
    Relative_L2_Error_Pct = Relative_L2_Error * 100,
    Numerical_Agreement =
      Relative_L2_Error <= coefficient_tolerance
  )

print(coefficient_agreement, n = Inf, width = Inf)


# 8B. Recover Original-Scale Coefficients ----------------------
#
# Standardized coefficients are useful for numerical
# comparisons but are not directly interpretable in their
# original measurement units.
#
# Dividing each standardized coefficient by its training
# standard deviation restores the original predictor scale.
# The intercept is adjusted to account for predictor centering.

recover_original_coefficients <- function(coefficients) {
  
  original_coefficients <- coefficients
  
  original_coefficients[-1] <-
    coefficients[-1] / train_sds
  
  original_coefficients[1] <-
    coefficients[1] -
    sum(original_coefficients[-1] * train_means)
  
  original_coefficients
}

original_scale_coefficients <- lapply(
  evaluation_coefficients,
  recover_original_coefficients
)

original_coefficient_comparison <- purrr::imap_dfr(
  original_scale_coefficients[
    c(
      "Ordinary Least Squares",
      "Original Baseline",
      "Theoretical Optimized"
    )
  ],
  function(coefficients, model_name) {
    
    tibble(
      Model = model_name,
      Feature = names(coefficients),
      Coefficient = as.numeric(coefficients)
    )
  }
)

original_coefficient_table <- original_coefficient_comparison %>%
  pivot_wider(
    names_from = Model,
    values_from = Coefficient
  )

print(original_coefficient_table, n = Inf, width = Inf)


# 8C. Verify Original-Scale Predictions -----------------------

coefficient_scale_validation <- purrr::imap_dfr(
  evaluation_coefficients,
  function(coefficients, model_name) {
    
    original_coefficients <-
      original_scale_coefficients[[model_name]]
    
    scaled_train <- drop(
      X_train_scaled %*% coefficients
    )
    
    unscaled_train <- drop(
      X_train %*% original_coefficients
    )
    
    scaled_test <- drop(
      X_test_scaled %*% coefficients
    )
    
    unscaled_test <- drop(
      X_test %*% original_coefficients
    )
    
    tibble(
      Model = model_name,
      Maximum_Training_Difference = max(
        abs(scaled_train - unscaled_train)
      ),
      Maximum_Testing_Difference = max(
        abs(scaled_test - unscaled_test)
      ),
      Passed = (
        Maximum_Training_Difference < 1e-6 &
          Maximum_Testing_Difference < 1e-6
      )
    )
  }
)

print(coefficient_scale_validation, n = Inf, width = Inf)

stopifnot(all(coefficient_scale_validation$Passed))


# 9. Generate Training and Testing Predictions ----------------
#
# Model coefficients remain fixed throughout evaluation.
# No model is refitted using testing observations.
#
# Employee metadata is retained exclusively for identification
# and diagnostic analysis.
#
# Residuals are defined as observed salary minus predicted
# salary. Positive residuals indicate underprediction, whereas
# negative residuals indicate overprediction.

generate_evaluation_predictions <- function(
    X,
    y,
    employee_data,
    partition,
    coefficients,
    model_name
) {
  
  stopifnot(
    all(metadata_columns %in% names(employee_data)),
    nrow(X) == length(y),
    nrow(X) == nrow(employee_data),
    ncol(X) == length(coefficients),
    !anyNA(employee_data$Employee_ID),
    anyDuplicated(employee_data$Employee_ID) == 0,
    identical(
      as.numeric(y),
      as.numeric(employee_data$Average_Salary)
    )
  )
  
  predicted <- drop(X %*% coefficients)
  
  stopifnot(all(is.finite(predicted)))
  
  tibble(
    Model = model_name,
    Partition = partition,
    Employee_ID = employee_data$Employee_ID,
    Occupation = employee_data$Occupation,
    Department = employee_data$Department,
    Tenure_Years = employee_data$Tenure_Years,
    Work_Arrangement = employee_data$Work_Arrangement,
    Actual_Salary = as.numeric(y),
    Predicted_Salary = predicted,
    Residual = Actual_Salary - Predicted_Salary,
    Absolute_Error = abs(Residual),
    Squared_Error = Residual^2
  )
}

evaluation_predictions <- purrr::imap_dfr(
  evaluation_coefficients,
  function(coefficients, model_name) {
    
    bind_rows(
      generate_evaluation_predictions(
        X_train_scaled,
        y_train,
        train_metadata,
        "Training",
        coefficients,
        model_name
      ),
      generate_evaluation_predictions(
        X_test_scaled,
        y_test,
        test_metadata,
        "Testing",
        coefficients,
        model_name
      )
    )
  }
)

prediction_validation <- evaluation_predictions %>%
  group_by(Model, Partition) %>%
  summarize(
    Observations = n(),
    Unique_Employees = n_distinct(Employee_ID),
    Missing_Employee_IDs = sum(is.na(Employee_ID)),
    Missing_Predictions = sum(is.na(Predicted_Salary)),
    Non_Finite_Predictions = sum(
      !is.finite(Predicted_Salary)
    ),
    .groups = "drop"
  ) %>%
  mutate(
    Expected_Observations = if_else(
      Partition == "Training",
      length(y_train),
      length(y_test)
    ),
    Passed = (
      Observations == Expected_Observations &
        Unique_Employees == Expected_Observations &
        Missing_Employee_IDs == 0 &
        Missing_Predictions == 0 &
        Non_Finite_Predictions == 0
    )
  )

print(prediction_validation, n = Inf, width = Inf)

stopifnot(
  nrow(prediction_validation) == 14,
  all(prediction_validation$Passed),
  nrow(evaluation_predictions) ==
    length(evaluation_coefficients) *
    (length(y_train) + length(y_test))
)

cat("\nAll employee predictions successfully validated.\n")


# 10. Calculate Predictive Performance Metrics ----------------
#
# MSE: Average squared prediction error.
#
# RMSE: Square root of MSE, expressed in salary dollars.
#
# MAE: Average absolute prediction error in salary dollars.
#
# R-squared: Proportion of observed response variation
# explained relative to the partition-specific mean.
#
# Mean residual: Direction and magnitude of average prediction
# bias.
#
# MAPE: Mean absolute percentage error. All observed salaries
# must be positive for this metric to be interpreted here.
#
# Testing R-squared may be negative when predictions perform
# worse than the partition-specific mean reference.

calculate_evaluation_metrics <- function(actual, predicted) {
  
  residual <- actual - predicted
  
  sse <- sum(residual^2)
  sst <- sum((actual - mean(actual))^2)
  
  tibble(
    Observations = length(actual),
    MSE = mean(residual^2),
    RMSE = sqrt(mean(residual^2)),
    MAE = mean(abs(residual)),
    R_Squared = if (sst > 0) 1 - sse / sst else NA_real_,
    MAPE_Pct = if (all(actual > 0)) {
      mean(abs(residual / actual)) * 100
    } else {
      NA_real_
    },
    Mean_Residual = mean(residual),
    Median_Absolute_Error = median(abs(residual)),
    Residual_SD = sd(residual)
  )
}

evaluation_metrics <- evaluation_predictions %>%
  group_by(Model, Partition) %>%
  group_modify(
    ~ calculate_evaluation_metrics(
      .x$Actual_Salary,
      .x$Predicted_Salary
    )
  ) %>%
  ungroup()

print(evaluation_metrics, n = Inf, width = Inf)

training_metrics <- evaluation_metrics %>%
  filter(Partition == "Training") %>%
  arrange(RMSE)

testing_metrics <- evaluation_metrics %>%
  filter(Partition == "Testing") %>%
  arrange(RMSE)

cat("\nTraining performance:\n")
print(training_metrics, n = Inf, width = Inf)

cat("\nTesting performance:\n")
print(testing_metrics, n = Inf, width = Inf)


# 11. Evaluate Predictive Agreement ---------------------------
#
# Predictive differences are evaluated against OLS using the
# same held-out observations.
#
# Prediction-level agreement is assessed separately from
# aggregate error metrics because similar RMSE values do not
# necessarily imply identical individual predictions.

ols_test_metrics <- testing_metrics %>%
  filter(Model == "Ordinary Least Squares")

mean_test_metrics <- testing_metrics %>%
  filter(Model == "Mean Salary Benchmark")

predictive_comparison <- testing_metrics %>%
  mutate(
    OLS_RMSE = ols_test_metrics$RMSE,
    RMSE_Difference = RMSE - OLS_RMSE,
    RMSE_Difference_Pct =
      (RMSE_Difference / OLS_RMSE) * 100,
    MAE_Difference = MAE - ols_test_metrics$MAE,
    R_Squared_Difference =
      R_Squared - ols_test_metrics$R_Squared,
    Mean_Benchmark_RMSE = mean_test_metrics$RMSE,
    Benchmark_RMSE_Improvement_Pct =
      (
        (Mean_Benchmark_RMSE - RMSE) /
          Mean_Benchmark_RMSE
      ) * 100
  )

print(predictive_comparison, n = Inf, width = Inf)

ols_testing_reference <- evaluation_predictions %>%
  filter(
    Model == "Ordinary Least Squares",
    Partition == "Testing"
  ) %>%
  select(
    Employee_ID,
    OLS_Prediction = Predicted_Salary
  )

prediction_agreement <- evaluation_predictions %>%
  filter(
    Partition == "Testing",
    Model %in% expected_configurations
  ) %>%
  left_join(
    ols_testing_reference,
    by = "Employee_ID"
  ) %>%
  mutate(
    Prediction_Difference =
      Predicted_Salary - OLS_Prediction
  ) %>%
  group_by(Model) %>%
  summarize(
    Observations = n(),
    Mean_Absolute_Prediction_Difference =
      mean(abs(Prediction_Difference)),
    Prediction_Difference_RMSE =
      sqrt(mean(Prediction_Difference^2)),
    Maximum_Absolute_Prediction_Difference =
      max(abs(Prediction_Difference)),
    Prediction_Correlation = cor(
      Predicted_Salary,
      OLS_Prediction
    ),
    .groups = "drop"
  )

print(prediction_agreement, n = Inf, width = Inf)


# 12. Assess Model Generalizability ----------------------------
#
# Training and testing error metrics are compared to assess
# preliminary evidence of generalization.
#
# A limited generalization gap does not establish external
# validity because both partitions originate from the same
# synthetic data-generating process.

generalization_summary <- evaluation_metrics %>%
  select(
    Model,
    Partition,
    RMSE,
    MAE,
    R_Squared
  ) %>%
  pivot_wider(
    names_from = Partition,
    values_from = c(RMSE, MAE, R_Squared)
  ) %>%
  mutate(
    RMSE_Gap = RMSE_Testing - RMSE_Training,
    RMSE_Gap_Pct =
      (RMSE_Gap / RMSE_Training) * 100,
    MAE_Gap = MAE_Testing - MAE_Training,
    R_Squared_Gap =
      R_Squared_Testing - R_Squared_Training,
    Within_Generalization_Tolerance =
      abs(RMSE_Gap_Pct) <= generalization_tolerance_pct
  )

print(generalization_summary, n = Inf, width = Inf)


# 13. Conduct Residual Analysis -------------------------------
#
# Residual diagnostics evaluate systematic prediction errors
# that may not be apparent in aggregate performance metrics.
#
# The theoretically optimized model is selected for detailed
# diagnostics based on the preceding training-only
# optimization analysis, rather than testing performance.

diagnostic_model <- "Theoretical Optimized"

diagnostic_predictions <- evaluation_predictions %>%
  filter(
    Model == diagnostic_model,
    Partition == "Testing"
  )

residual_summary <- diagnostic_predictions %>%
  summarize(
    Observations = n(),
    Mean_Residual = mean(Residual),
    Median_Residual = median(Residual),
    Residual_SD = sd(Residual),
    Minimum_Residual = min(Residual),
    Maximum_Residual = max(Residual),
    Q1_Residual = quantile(Residual, 0.25),
    Q3_Residual = quantile(Residual, 0.75),
    Residual_IQR = IQR(Residual),
    Underprediction_Pct = mean(Residual > 0) * 100,
    Overprediction_Pct = mean(Residual < 0) * 100,
    Exact_Prediction_Pct = mean(Residual == 0) * 100,
    Within_5000_Pct = mean(Absolute_Error <= 5000) * 100,
    Within_10000_Pct = mean(Absolute_Error <= 10000) * 100,
    Within_20000_Pct = mean(Absolute_Error <= 20000) * 100
  )

print(residual_summary, width = Inf)


# 13A. Examine Residuals by Occupation ------------------------
#
# Occupational residual summaries identify categories where
# the model may systematically overpredict or underpredict.
#
# These comparisons are descriptive and should be interpreted
# cautiously when occupational sample sizes are small.

occupation_residuals <- diagnostic_predictions %>%
  group_by(Occupation) %>%
  summarize(
    Observations = n(),
    Mean_Actual_Salary = mean(Actual_Salary),
    Mean_Predicted_Salary = mean(Predicted_Salary),
    Mean_Residual = mean(Residual),
    MAE = mean(Absolute_Error),
    RMSE = sqrt(mean(Squared_Error)),
    .groups = "drop"
  ) %>%
  mutate(
    Small_Sample = Observations < 10
  ) %>%
  arrange(desc(RMSE))

print(occupation_residuals, n = Inf, width = Inf)


# 13B. Examine Residuals by Tenure ----------------------------

tenure_residuals <- diagnostic_predictions %>%
  mutate(
    Tenure_Group = cut(
      Tenure_Years,
      breaks = c(-Inf, 1, 3, 5, 10, Inf),
      labels = c(
        "Less than 1 year",
        "1 to <3 years",
        "3 to <5 years",
        "5 to <10 years",
        "10+ years"
      ),
      right = FALSE
    )
  ) %>%
  group_by(Tenure_Group) %>%
  summarize(
    Observations = n(),
    Mean_Residual = mean(Residual),
    MAE = mean(Absolute_Error),
    RMSE = sqrt(mean(Squared_Error)),
    .groups = "drop"
  ) %>%
  mutate(
    Small_Sample = Observations < 10
  )

print(tenure_residuals, n = Inf, width = Inf)


# 13C. Examine Largest Prediction Errors ----------------------
#
# The largest absolute errors are retained for diagnostic
# interpretation. Observations are not removed solely because
# their prediction errors are large.

largest_prediction_errors <- diagnostic_predictions %>%
  arrange(desc(Absolute_Error)) %>%
  slice_head(n = 10) %>%
  select(
    Employee_ID,
    Occupation,
    Tenure_Years,
    Actual_Salary,
    Predicted_Salary,
    Residual,
    Absolute_Error
  )

print(largest_prediction_errors, n = Inf, width = Inf)


# 14. Evaluate Research Hypotheses -----------------------------
#
# Hypotheses are assessed descriptively against the criteria
# established in Section 4.
#
# Failure to satisfy a threshold does not establish statistical
# significance or invalidate the underlying optimization
# algorithm.

fully_converged_models <- c(
  "Original Baseline",
  "Experimental Baseline",
  "Theoretical Baseline"
)

h1_results <- coefficient_agreement %>%
  filter(Model %in% fully_converged_models)

h2_results <- predictive_comparison %>%
  filter(Model %in% fully_converged_models)

h3_results <- predictive_comparison %>%
  filter(Model == diagnostic_model)

h4_results <- generalization_summary %>%
  filter(Model == diagnostic_model)

optimized_iteration_reduction <- optimization_summary %>%
  filter(Configuration == diagnostic_model) %>%
  pull(Iteration_Reduction_Pct)

stopifnot(
  nrow(h1_results) == 3,
  nrow(h2_results) == 3,
  nrow(h3_results) == 1,
  nrow(h4_results) == 1,
  length(optimized_iteration_reduction) == 1
)

hypothesis_evaluation <- tibble(
  Hypothesis = c("H1", "H2", "H3", "H4"),
  Objective = c(
    "Numerical coefficient agreement",
    "Held-out predictive equivalence",
    "Optimization effectiveness",
    "Preliminary generalizability"
  ),
  Criterion = c(
    paste0(
      "Relative coefficient error <= ",
      coefficient_tolerance * 100,
      "%"
    ),
    paste0(
      "Absolute testing RMSE difference <= ",
      predictive_tolerance_pct,
      "%"
    ),
    paste0(
      "Absolute testing RMSE difference <= ",
      optimization_tolerance_pct,
      "%; iteration reduction >= ",
      iteration_reduction_threshold_pct,
      "%"
    ),
    paste0(
      "Absolute RMSE gap <= ",
      generalization_tolerance_pct,
      "%"
    )
  ),
  Observed_Result = c(
    paste0(
      scales::number(
        max(h1_results$Relative_L2_Error_Pct),
        accuracy = 0.000001
      ),
      "%"
    ),
    paste0(
      scales::number(
        max(abs(h2_results$RMSE_Difference_Pct)),
        accuracy = 0.000001
      ),
      "%"
    ),
    paste0(
      scales::number(
        abs(h3_results$RMSE_Difference_Pct),
        accuracy = 0.0001
      ),
      "% RMSE difference; ",
      scales::number(
        optimized_iteration_reduction,
        accuracy = 0.01
      ),
      "% fewer iterations"
    ),
    paste0(
      scales::number(
        abs(h4_results$RMSE_Gap_Pct),
        accuracy = 0.01
      ),
      "%"
    )
  ),
  Supported = c(
    all(h1_results$Numerical_Agreement),
    all(
      abs(h2_results$RMSE_Difference_Pct) <=
        predictive_tolerance_pct
    ),
    (
      abs(h3_results$RMSE_Difference_Pct) <=
        optimization_tolerance_pct &
        optimized_iteration_reduction >=
        iteration_reduction_threshold_pct
    ),
    (
      abs(h4_results$RMSE_Gap_Pct) <=
        generalization_tolerance_pct
    )
  )
) %>%
  mutate(
    Conclusion = if_else(
      Supported,
      "Descriptively Supported",
      "Threshold Not Satisfied"
    )
  )

print(hypothesis_evaluation, n = Inf, width = Inf)


# 15. Establish Visualization Theme ---------------------------

evaluation_navy <- "#17324F"
evaluation_teal <- "#217D87"
evaluation_slate <- "#64748B"
evaluation_light <- "#DCEBF0"
evaluation_gold <- "#B58A43"

evaluation_colors <- c(
  "Mean Salary Benchmark" = "#CBD5E1",
  "Ordinary Least Squares" = "#64748B",
  "Original Baseline" = "#94A3B8",
  "Experimental Baseline" = "#457B9D",
  "Experimental Optimized" = "#217D87",
  "Theoretical Baseline" = "#B58A43",
  "Theoretical Optimized" = "#17324F"
)

evaluation_theme <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(
      size = 17,
      face = "bold",
      color = evaluation_navy
    ),
    plot.subtitle = element_text(
      size = 11,
      color = evaluation_slate,
      margin = margin(b = 12)
    ),
    plot.caption = element_text(
      size = 9,
      color = evaluation_slate,
      hjust = 0,
      margin = margin(t = 12)
    ),
    axis.title = element_text(
      face = "bold",
      color = evaluation_navy
    ),
    axis.text = element_text(
      color = evaluation_slate
    ),
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_blank(),
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.title.position = "plot",
    plot.caption.position = "plot",
    plot.margin = margin(15, 20, 15, 15),
    strip.text = element_text(
      face = "bold",
      color = evaluation_navy
    )
  )

salary_axis <- scales::label_dollar(
  accuracy = 1,
  scale = 0.001,
  suffix = "K"
)


# 16. Generate Evaluation Visualizations -----------------------


# 16A. Standardized Coefficient Agreement ---------------------

coefficient_plot_data <- coefficient_comparison %>%
  filter(
    Model %in% c(
      "Original Baseline",
      "Theoretical Optimized"
    )
  )

p_coefficient_agreement <- ggplot(
  coefficient_plot_data,
  aes(
    x = OLS_Coefficient,
    y = GD_Coefficient,
    color = Model
  )
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    linetype = "dashed",
    color = evaluation_slate
  ) +
  geom_point(size = 3, alpha = 0.85) +
  facet_wrap(~ Model) +
  scale_color_manual(values = evaluation_colors) +
  scale_x_continuous(labels = salary_axis) +
  scale_y_continuous(labels = salary_axis) +
  coord_equal() +
  labs(
    title = "Gradient Descent Coefficient Agreement",
    subtitle = paste(
      "Standardized coefficient estimates compared",
      "with ordinary least squares"
    ),
    x = "OLS Coefficient",
    y = "Gradient Descent Coefficient",
    caption = paste(
      "Dashed line represents exact coefficient agreement.",
      "Each point represents one model parameter."
    )
  ) +
  evaluation_theme +
  theme(legend.position = "none")

print(p_coefficient_agreement)


# 16B. Held-Out Testing Performance ---------------------------

testing_plot_data <- testing_metrics %>%
  mutate(
    Model = forcats::fct_reorder(Model, RMSE)
  )

p_testing_performance <- ggplot(
  testing_plot_data,
  aes(
    x = RMSE,
    y = Model,
    fill = Model
  )
) +
  geom_col(width = 0.65) +
  geom_text(
    aes(label = scales::dollar(RMSE, accuracy = 1)),
    hjust = -0.15,
    size = 3.8,
    color = evaluation_navy
  ) +
  scale_fill_manual(values = evaluation_colors) +
  scale_x_continuous(
    labels = salary_axis,
    expand = expansion(mult = c(0, 0.22))
  ) +
  labs(
    title = "Predictive Performance on Unseen Employees",
    subtitle = "Root mean squared error across model configurations",
    x = "Testing RMSE",
    y = NULL,
    caption = paste(
      "Lower RMSE indicates smaller prediction errors.",
      "Testing partition: 200 synthetic employees."
    )
  ) +
  evaluation_theme +
  theme(legend.position = "none")

print(p_testing_performance)


# 16C. Training and Testing Performance -----------------------

generalization_plot_data <- evaluation_metrics %>%
  mutate(
    Model = factor(
      Model,
      levels = rev(evaluation_model_order)
    ),
    Partition = factor(
      Partition,
      levels = c("Training", "Testing")
    )
  )

p_generalization <- ggplot(
  generalization_plot_data,
  aes(
    x = RMSE,
    y = Model,
    fill = Partition
  )
) +
  geom_col(
    position = position_dodge(width = 0.75),
    width = 0.65
  ) +
  scale_fill_manual(
    values = c(
      "Training" = evaluation_navy,
      "Testing" = evaluation_teal
    )
  ) +
  scale_x_continuous(labels = salary_axis) +
  labs(
    title = "Training and Testing Prediction Error",
    subtitle = "Comparative assessment of model generalizability",
    x = "Root Mean Squared Error",
    y = NULL,
    caption = paste(
      "Training: 800 observations.",
      "Testing: 200 observations.",
      "Both partitions originate from synthetic data."
    )
  ) +
  evaluation_theme

print(p_generalization)


# 16D. Actual vs. Predicted Employee Compensation -------------

actual_predicted_limits <- range(
  c(
    diagnostic_predictions$Actual_Salary,
    diagnostic_predictions$Predicted_Salary
  )
)

p_actual_predicted <- ggplot(
  diagnostic_predictions,
  aes(
    x = Actual_Salary,
    y = Predicted_Salary
  )
) +
  geom_abline(
    slope = 1,
    intercept = 0,
    color = evaluation_gold,
    linetype = "dashed",
    linewidth = 0.9
  ) +
  geom_point(
    color = evaluation_teal,
    alpha = 0.65,
    size = 2.6
  ) +
  scale_x_continuous(labels = salary_axis) +
  scale_y_continuous(labels = salary_axis) +
  coord_equal(
    xlim = actual_predicted_limits,
    ylim = actual_predicted_limits
  ) +
  labs(
    title = "Actual vs. Predicted Employee Compensation",
    subtitle = paste0(
      "Optimized gradient descent | Testing R-squared: ",
      scales::number(
        h3_results$R_Squared,
        accuracy = 0.001
      ),
      " | RMSE: ",
      scales::dollar(h3_results$RMSE, accuracy = 1)
    ),
    x = "Actual Salary",
    y = "Predicted Salary",
    caption = paste(
      "The diagonal represents perfect prediction.",
      "Each point represents one held-out employee."
    )
  ) +
  evaluation_theme

print(p_actual_predicted)


# 16E. Residuals vs. Predicted Salary --------------------------
#
# A smooth residual trend is included to identify potential
# systematic prediction bias across compensation levels.

p_residual_fitted <- ggplot(
  diagnostic_predictions,
  aes(
    x = Predicted_Salary,
    y = Residual
  )
) +
  geom_hline(
    yintercept = 0,
    color = evaluation_gold,
    linetype = "dashed",
    linewidth = 0.8
  ) +
  geom_point(
    color = evaluation_teal,
    alpha = 0.65,
    size = 2.4
  ) +
  geom_smooth(
    method = "loess",
    formula = y ~ x,
    se = FALSE,
    color = evaluation_navy,
    linewidth = 1
  ) +
  scale_x_continuous(labels = salary_axis) +
  scale_y_continuous(labels = salary_axis) +
  labs(
    title = "Residuals vs. Predicted Compensation",
    subtitle = "Diagnostic assessment of systematic prediction error",
    x = "Predicted Salary",
    y = "Residual",
    caption = paste(
      "Positive residuals indicate underprediction;",
      "negative residuals indicate overprediction."
    )
  ) +
  evaluation_theme

print(p_residual_fitted)


# 16F. Residual Distribution ---------------------------------

p_residual_distribution <- ggplot(
  diagnostic_predictions,
  aes(x = Residual)
) +
  geom_histogram(
    aes(y = after_stat(density)),
    bins = 25,
    fill = evaluation_teal,
    color = "white",
    alpha = 0.85
  ) +
  geom_density(
    color = evaluation_navy,
    linewidth = 1.1
  ) +
  geom_vline(
    xintercept = 0,
    color = evaluation_gold,
    linetype = "dashed",
    linewidth = 0.9
  ) +
  geom_vline(
    xintercept = mean(diagnostic_predictions$Residual),
    color = evaluation_navy,
    linewidth = 0.9
  ) +
  scale_x_continuous(labels = salary_axis) +
  labs(
    title = "Distribution of Testing Residuals",
    subtitle = paste0(
      "Mean residual: ",
      scales::dollar(
        mean(diagnostic_predictions$Residual),
        accuracy = 1
      )
    ),
    x = "Prediction Residual",
    y = "Density",
    caption = paste(
      "Gold dashed line represents zero error.",
      "Navy line represents the observed mean residual."
    )
  ) +
  evaluation_theme

print(p_residual_distribution)


# 16G. Normal Quantile-Quantile Plot ---------------------------
#
# The Q-Q plot provides a graphical assessment of residual
# distributional shape. Normal residuals are not required for
# computing predictive performance or fitting least squares.

p_residual_qq <- ggplot(
  diagnostic_predictions,
  aes(sample = Residual)
) +
  stat_qq(
    color = evaluation_teal,
    size = 2.5,
    alpha = 0.7
  ) +
  stat_qq_line(
    color = evaluation_gold,
    linetype = "dashed",
    linewidth = 0.9
  ) +
  scale_y_continuous(labels = salary_axis) +
  labs(
    title = "Normal Q-Q Plot of Testing Residuals",
    subtitle = "Graphical assessment of residual distributional shape",
    x = "Theoretical Normal Quantiles",
    y = "Observed Residual Quantiles",
    caption = paste(
      "Departures from the reference line indicate",
      "departures from a normal distribution."
    )
  ) +
  evaluation_theme

print(p_residual_qq)


# 16H. Occupational Prediction Bias ---------------------------

occupation_plot_data <- occupation_residuals %>%
  mutate(
    Occupation = forcats::fct_reorder(
      Occupation,
      Mean_Residual
    ),
    Direction = if_else(
      Mean_Residual >= 0,
      "Underprediction",
      "Overprediction"
    )
  )

p_occupation_residuals <- ggplot(
  occupation_plot_data,
  aes(
    x = Mean_Residual,
    y = Occupation,
    fill = Direction
  )
) +
  geom_vline(
    xintercept = 0,
    color = evaluation_slate,
    linewidth = 0.7
  ) +
  geom_col(width = 0.65) +
  geom_text(
    aes(
      label = paste0(
        scales::dollar(Mean_Residual, accuracy = 1),
        " (n=", Observations, ")"
      ),
      hjust = if_else(Mean_Residual >= 0, -0.1, 1.1)
    ),
    size = 3.3,
    color = evaluation_navy
  ) +
  scale_fill_manual(
    values = c(
      "Underprediction" = evaluation_teal,
      "Overprediction" = evaluation_navy
    )
  ) +
  scale_x_continuous(
    labels = salary_axis,
    expand = expansion(mult = c(0.4, 0.4))
  ) +
  labs(
    title = "Prediction Bias Across Occupational Categories",
    subtitle = "Mean testing residual by occupation",
    x = "Mean Residual",
    y = NULL,
    caption = paste(
      "Sample sizes are displayed beside each estimate.",
      "Small groups require cautious interpretation."
    )
  ) +
  evaluation_theme

print(p_occupation_residuals)


# 17. Generate Publication-Quality GT Tables ------------------

evaluation_table_style <- function(table) {
  
  table %>%
    tab_options(
      table.font.names = c("Arial", "Helvetica"),
      table.font.size = px(13),
      heading.background.color = evaluation_navy,
      heading.title.font.size = px(20),
      heading.title.font.weight = "bold",
      heading.subtitle.font.size = px(13),
      column_labels.background.color = evaluation_light,
      column_labels.font.weight = "bold",
      row.striping.include_table_body = TRUE,
      row.striping.background_color = "#F3F7FA",
      table.border.top.color = evaluation_navy,
      table.border.bottom.color = evaluation_navy,
      data_row.padding = px(8)
    ) %>%
    tab_style(
      style = cell_text(color = "white"),
      locations = cells_title()
    ) %>%
    tab_style(
      style = cell_text(color = evaluation_navy),
      locations = cells_column_labels(
        columns = everything()
      )
    )
}


# 17A. Predictive Performance Scorecard ------------------------

predictive_scorecard <- predictive_comparison %>%
  select(
    Model,
    RMSE,
    MAE,
    R_Squared,
    MAPE_Pct,
    Mean_Residual,
    RMSE_Difference_Pct,
    Benchmark_RMSE_Improvement_Pct
  ) %>%
  arrange(RMSE)

gt_predictive_scorecard <- predictive_scorecard %>%
  gt() %>%
  tab_header(
    title = "Predictive Performance Scorecard",
    subtitle = "Held-out testing observations (n = 200)"
  ) %>%
  cols_label(
    Model = "Model",
    RMSE = "RMSE",
    MAE = "MAE",
    R_Squared = "R²",
    MAPE_Pct = "MAPE",
    Mean_Residual = "Mean Residual",
    RMSE_Difference_Pct = "RMSE vs. OLS",
    Benchmark_RMSE_Improvement_Pct = "Benchmark Improvement"
  ) %>%
  fmt_currency(
    columns = c(RMSE, MAE, Mean_Residual),
    decimals = 2
  ) %>%
  fmt_number(
    columns = R_Squared,
    decimals = 4
  ) %>%
  fmt_number(
    columns = c(
      MAPE_Pct,
      RMSE_Difference_Pct,
      Benchmark_RMSE_Improvement_Pct
    ),
    decimals = 4,
    pattern = "{x}%"
  ) %>%
  tab_style(
    style = list(
      cell_fill(color = evaluation_light),
      cell_text(
        color = evaluation_navy,
        weight = "bold"
      )
    ),
    locations = cells_body(
      rows = Model == diagnostic_model
    )
  ) %>%
  tab_source_note(
    source_note = paste(
      "Highlighted configuration was selected using",
      "training-only optimization results."
    )
  ) %>%
  evaluation_table_style()

gt_predictive_scorecard


# 17B. Coefficient Agreement Scorecard -------------------------

gt_coefficient_agreement <- coefficient_agreement %>%
  select(
    Model,
    Mean_Absolute_Difference,
    Maximum_Absolute_Difference,
    Relative_L2_Error_Pct,
    Coefficient_Correlation
  ) %>%
  gt() %>%
  tab_header(
    title = "Coefficient Agreement",
    subtitle = "Gradient descent relative to ordinary least squares"
  ) %>%
  cols_label(
    Model = "Model",
    Mean_Absolute_Difference = "Mean Absolute Difference",
    Maximum_Absolute_Difference = "Maximum Difference",
    Relative_L2_Error_Pct = "Relative L2 Error",
    Coefficient_Correlation = "Correlation"
  ) %>%
  fmt_currency(
    columns = c(
      Mean_Absolute_Difference,
      Maximum_Absolute_Difference
    ),
    decimals = 6
  ) %>%
  fmt_number(
    columns = Relative_L2_Error_Pct,
    decimals = 6,
    pattern = "{x}%"
  ) %>%
  fmt_number(
    columns = Coefficient_Correlation,
    decimals = 8
  ) %>%
  tab_source_note(
    source_note = paste(
      "Coefficient comparisons use the standardized",
      "design matrix."
    )
  ) %>%
  evaluation_table_style()

gt_coefficient_agreement


# 17C. Generalization Scorecard -------------------------------

gt_generalization <- generalization_summary %>%
  select(
    Model,
    RMSE_Training,
    RMSE_Testing,
    RMSE_Gap,
    RMSE_Gap_Pct,
    R_Squared_Training,
    R_Squared_Testing
  ) %>%
  gt() %>%
  tab_header(
    title = "Model Generalization Scorecard",
    subtitle = "Training and testing performance comparison"
  ) %>%
  cols_label(
    Model = "Model",
    RMSE_Training = "Training RMSE",
    RMSE_Testing = "Testing RMSE",
    RMSE_Gap = "RMSE Gap",
    RMSE_Gap_Pct = "Relative Gap",
    R_Squared_Training = "Training R²",
    R_Squared_Testing = "Testing R²"
  ) %>%
  fmt_currency(
    columns = c(
      RMSE_Training,
      RMSE_Testing,
      RMSE_Gap
    ),
    decimals = 2
  ) %>%
  fmt_number(
    columns = RMSE_Gap_Pct,
    decimals = 2,
    pattern = "{x}%"
  ) %>%
  fmt_number(
    columns = c(
      R_Squared_Training,
      R_Squared_Testing
    ),
    decimals = 4
  ) %>%
  evaluation_table_style()

gt_generalization


# 17D. Original-Scale Coefficient Table -----------------------

gt_original_coefficients <- original_coefficient_table %>%
  gt() %>%
  tab_header(
    title = "Original-Scale Regression Coefficients",
    subtitle = "Compensation estimates in original predictor units"
  ) %>%
  cols_label(
    Feature = "Predictor"
  ) %>%
  fmt_currency(
    columns = where(is.numeric),
    decimals = 2
  ) %>%
  tab_source_note(
    source_note = paste(
      "Coefficients describe conditional associations,",
      "not causal compensation effects."
    )
  ) %>%
  evaluation_table_style()

gt_original_coefficients


# 17E. Occupational Residual Scorecard ------------------------

gt_occupation_residuals <- occupation_residuals %>%
  select(
    Occupation,
    Observations,
    Mean_Actual_Salary,
    Mean_Predicted_Salary,
    Mean_Residual,
    MAE,
    RMSE,
    Small_Sample
  ) %>%
  gt() %>%
  tab_header(
    title = "Occupational Residual Scorecard",
    subtitle = "Theoretically optimized gradient descent"
  ) %>%
  cols_label(
    Occupation = "Occupation",
    Observations = "Employees",
    Mean_Actual_Salary = "Actual Mean",
    Mean_Predicted_Salary = "Predicted Mean",
    Mean_Residual = "Mean Residual",
    MAE = "MAE",
    RMSE = "RMSE",
    Small_Sample = "Small Sample"
  ) %>%
  fmt_currency(
    columns = c(
      Mean_Actual_Salary,
      Mean_Predicted_Salary,
      Mean_Residual,
      MAE,
      RMSE
    ),
    decimals = 2
  ) %>%
  tab_source_note(
    source_note = paste(
      "Groups with fewer than 10 testing observations",
      "are flagged for cautious interpretation."
    )
  ) %>%
  evaluation_table_style()

gt_occupation_residuals


# 17F. Research Hypothesis Scorecard --------------------------

gt_hypothesis_evaluation <- hypothesis_evaluation %>%
  select(
    Hypothesis,
    Objective,
    Criterion,
    Observed_Result,
    Conclusion
  ) %>%
  gt() %>%
  tab_header(
    title = "Research Hypothesis Evaluation",
    subtitle = "Descriptive assessment of predefined criteria"
  ) %>%
  cols_label(
    Hypothesis = "Hypothesis",
    Objective = "Objective",
    Criterion = "Evaluation Criterion",
    Observed_Result = "Observed Result",
    Conclusion = "Conclusion"
  ) %>%
  tab_style(
    style = list(
      cell_fill(color = evaluation_light),
      cell_text(
        color = evaluation_navy,
        weight = "bold"
      )
    ),
    locations = cells_body(
      columns = Conclusion,
      rows = Conclusion == "Descriptively Supported"
    )
  ) %>%
  tab_source_note(
    source_note = paste(
      "These evaluations are descriptive and do not",
      "represent formal statistical hypothesis tests."
    )
  ) %>%
  evaluation_table_style()

gt_hypothesis_evaluation


# 18. Validate Analytical Results -----------------------------
#
# Computational validation is distinguished from research
# hypothesis evaluation. An unsupported research hypothesis
# is a legitimate finding rather than a computational error.

optimized_training_metrics <- training_metrics %>%
  filter(Model == diagnostic_model)

optimized_reference_mse <- optimization_summary %>%
  filter(Configuration == diagnostic_model) %>%
  pull(Final_MSE)

ols_training_metrics <- training_metrics %>%
  filter(Model == "Ordinary Least Squares")

gd_training_metrics <- training_metrics %>%
  filter(Model %in% expected_configurations)

evaluation_validation <- tibble(
  Validation = c(
    "Expected model count",
    "Expected prediction count",
    "Prediction completeness",
    "Expected metric count",
    "Finite evaluation metrics",
    "Nonnegative error metrics",
    "RMSE and MSE consistency",
    "OLS benchmark reproduced",
    "OLS training objective optimality",
    "Optimized training MSE reproduced",
    "Original-scale coefficient consistency",
    "Residual accounting",
    "Occupational observation accounting",
    "Tenure observation accounting",
    "Complete hypothesis evaluation"
  ),
  Passed = c(
    length(evaluation_coefficients) == 7,
    nrow(evaluation_predictions) ==
      7 * (length(y_train) + length(y_test)),
    all(prediction_validation$Passed),
    nrow(evaluation_metrics) == 14,
    all(is.finite(
      as.matrix(
        evaluation_metrics %>%
          select(where(is.numeric))
      )
    )),
    all(
      evaluation_metrics$MSE >= 0 &
        evaluation_metrics$RMSE >= 0 &
        evaluation_metrics$MAE >= 0
    ),
    isTRUE(all.equal(
      evaluation_metrics$RMSE^2,
      evaluation_metrics$MSE,
      tolerance = 1e-10
    )),
    isTRUE(all.equal(
      ols_training_metrics$MSE,
      ols_mse,
      tolerance = 1e-8
    )),
    all(
      gd_training_metrics$MSE >=
        ols_training_metrics$MSE * (1 - 1e-10)
    ),
    isTRUE(all.equal(
      optimized_training_metrics$MSE,
      optimized_reference_mse,
      tolerance = 1e-8
    )),
    all(coefficient_scale_validation$Passed),
    all(
      abs(
        evaluation_predictions$Actual_Salary -
          evaluation_predictions$Predicted_Salary -
          evaluation_predictions$Residual
      ) < 1e-8
    ),
    sum(occupation_residuals$Observations) == length(y_test),
    sum(tenure_residuals$Observations) == length(y_test),
    nrow(hypothesis_evaluation) == 4 &&
      all(!is.na(hypothesis_evaluation$Supported))
  )
)

print(evaluation_validation, n = Inf, width = Inf)

stopifnot(all(evaluation_validation$Passed))

cat("\nAll analytical evaluation checks passed.\n")


# 19. Export Evaluation Figures -------------------------------

evaluation_figures <- list(
  "evaluation_coefficient_agreement.png" =
    p_coefficient_agreement,
  "evaluation_testing_performance.png" =
    p_testing_performance,
  "evaluation_generalization.png" =
    p_generalization,
  "evaluation_actual_vs_predicted.png" =
    p_actual_predicted,
  "evaluation_residuals_vs_fitted.png" =
    p_residual_fitted,
  "evaluation_residual_distribution.png" =
    p_residual_distribution,
  "evaluation_residual_qq.png" =
    p_residual_qq,
  "evaluation_occupation_residuals.png" =
    p_occupation_residuals
)

for (figure_name in names(evaluation_figures)) {
  
  ggsave(
    filename = file.path("figures", figure_name),
    plot = evaluation_figures[[figure_name]],
    width = 11,
    height = 6.5,
    units = "in",
    dpi = 300,
    bg = "white"
  )
}


# 20. Export Publication-Quality Tables -----------------------

evaluation_tables <- list(
  "evaluation_predictive_scorecard.html" =
    gt_predictive_scorecard,
  "evaluation_coefficient_agreement.html" =
    gt_coefficient_agreement,
  "evaluation_generalization_scorecard.html" =
    gt_generalization,
  "evaluation_original_coefficients.html" =
    gt_original_coefficients,
  "evaluation_occupation_residuals.html" =
    gt_occupation_residuals,
  "evaluation_hypothesis_scorecard.html" =
    gt_hypothesis_evaluation
)

for (table_name in names(evaluation_tables)) {
  
  gt::gtsave(
    data = evaluation_tables[[table_name]],
    filename = table_name,
    path = "results"
  )
}


# 21. Export Analytical Results -------------------------------

evaluation_exports <- list(
  "evaluation_parameters.csv" =
    evaluation_parameters,
  "evaluation_input_validation.csv" =
    input_validation,
  "evaluation_ols_benchmark.csv" =
    ols_benchmark_summary,
  "evaluation_model_summary.csv" =
    evaluation_model_summary,
  "evaluation_coefficient_comparison.csv" =
    coefficient_comparison,
  "evaluation_coefficient_agreement.csv" =
    coefficient_agreement,
  "evaluation_original_coefficients.csv" =
    original_coefficient_comparison,
  "evaluation_coefficient_scale_validation.csv" =
    coefficient_scale_validation,
  "evaluation_predictions.csv" =
    evaluation_predictions,
  "evaluation_prediction_validation.csv" =
    prediction_validation,
  "evaluation_metrics.csv" =
    evaluation_metrics,
  "evaluation_training_metrics.csv" =
    training_metrics,
  "evaluation_testing_metrics.csv" =
    testing_metrics,
  "evaluation_predictive_comparison.csv" =
    predictive_comparison,
  "evaluation_prediction_agreement.csv" =
    prediction_agreement,
  "evaluation_generalization.csv" =
    generalization_summary,
  "evaluation_residual_summary.csv" =
    residual_summary,
  "evaluation_occupation_residuals.csv" =
    occupation_residuals,
  "evaluation_tenure_residuals.csv" =
    tenure_residuals,
  "evaluation_largest_prediction_errors.csv" =
    largest_prediction_errors,
  "evaluation_hypothesis_results.csv" =
    hypothesis_evaluation,
  "evaluation_validation.csv" =
    evaluation_validation
)

stopifnot(
  all(vapply(
    evaluation_exports,
    function(x) {
      is.data.frame(x) &&
        nrow(x) > 0 &&
        ncol(x) > 0
    },
    logical(1)
  ))
)

for (export_name in names(evaluation_exports)) {
  
  readr::write_csv(
    evaluation_exports[[export_name]],
    file.path("results", export_name)
  )
}


# 22. Verify Exported Files -----------------------------------

csv_export_validation <- purrr::imap_dfr(
  evaluation_exports,
  function(expected, file_name) {
    
    file_path <- file.path("results", file_name)
    
    if (!file.exists(file_path)) {
      stop("Missing CSV export: ", file_path)
    }
    
    imported <- readr::read_csv(
      file_path,
      show_col_types = FALSE
    )
    
    tibble(
      File = file_path,
      Expected_Rows = nrow(expected),
      Exported_Rows = nrow(imported),
      Expected_Columns = ncol(expected),
      Exported_Columns = ncol(imported),
      Column_Names_Valid = identical(
        names(expected),
        names(imported)
      ),
      Export_Valid = (
        Expected_Rows == Exported_Rows &
          Expected_Columns == Exported_Columns &
          Column_Names_Valid &
          file.info(file_path)$size > 0
      )
    )
  }
)

visual_export_validation <- tibble(
  File = c(
    file.path("figures", names(evaluation_figures)),
    file.path("results", names(evaluation_tables))
  ),
  Type = c(
    rep("Figure", length(evaluation_figures)),
    rep("HTML Table", length(evaluation_tables))
  )
) %>%
  mutate(
    Exists = file.exists(File),
    File_Size_KB = file.info(File)$size / 1024,
    Export_Valid = (
      Exists &
        is.finite(File_Size_KB) &
        File_Size_KB > 0
    )
  )

print(csv_export_validation, n = Inf, width = Inf)
print(visual_export_validation, n = Inf, width = Inf)

stopifnot(
  all(csv_export_validation$Export_Valid),
  all(visual_export_validation$Export_Valid)
)

evaluation_export_summary <- tibble(
  Output = c("CSV Files", "Figures", "HTML Tables"),
  Expected = c(
    length(evaluation_exports),
    length(evaluation_figures),
    length(evaluation_tables)
  ),
  Successful = c(
    sum(csv_export_validation$Export_Valid),
    sum(
      visual_export_validation$Export_Valid &
        visual_export_validation$Type == "Figure"
    ),
    sum(
      visual_export_validation$Export_Valid &
        visual_export_validation$Type == "HTML Table"
    )
  )
) %>%
  mutate(
    Failed = Expected - Successful,
    Success_Pct = Successful / Expected * 100
  )

print(evaluation_export_summary, width = Inf)

stopifnot(all(evaluation_export_summary$Failed == 0))


# 23. Research Findings and Discussion ------------------------
#
# Findings are generated directly from the observed evaluation
# results to prevent outdated numerical interpretations when
# the analytical pipeline is reproduced.

optimized_testing <- testing_metrics %>%
  filter(Model == diagnostic_model)

optimized_generalization <- generalization_summary %>%
  filter(Model == diagnostic_model)

optimized_comparison <- predictive_comparison %>%
  filter(Model == diagnostic_model)

evaluation_research_summary <- tibble(
  Finding = c(
    "Optimized training RMSE",
    "Optimized testing RMSE",
    "Optimized testing MAE",
    "Optimized testing R-squared",
    "Optimized testing MAPE",
    "OLS testing RMSE",
    "Optimized RMSE difference from OLS",
    "Optimized relative RMSE difference",
    "Mean benchmark testing RMSE",
    "Improvement over mean benchmark",
    "Training/testing RMSE gap",
    "Training/testing relative RMSE gap",
    "Mean testing residual",
    "Optimization iteration reduction",
    "Hypotheses descriptively supported"
  ),
  Result = c(
    scales::dollar(
      optimized_training_metrics$RMSE,
      accuracy = 0.01
    ),
    scales::dollar(
      optimized_testing$RMSE,
      accuracy = 0.01
    ),
    scales::dollar(
      optimized_testing$MAE,
      accuracy = 0.01
    ),
    scales::number(
      optimized_testing$R_Squared,
      accuracy = 0.0001
    ),
    paste0(
      scales::number(
        optimized_testing$MAPE_Pct,
        accuracy = 0.01
      ),
      "%"
    ),
    scales::dollar(
      ols_test_metrics$RMSE,
      accuracy = 0.01
    ),
    scales::dollar(
      optimized_comparison$RMSE_Difference,
      accuracy = 0.01
    ),
    paste0(
      scales::number(
        optimized_comparison$RMSE_Difference_Pct,
        accuracy = 0.0001
      ),
      "%"
    ),
    scales::dollar(
      mean_test_metrics$RMSE,
      accuracy = 0.01
    ),
    paste0(
      scales::number(
        optimized_comparison$Benchmark_RMSE_Improvement_Pct,
        accuracy = 0.01
      ),
      "%"
    ),
    scales::dollar(
      optimized_generalization$RMSE_Gap,
      accuracy = 0.01
    ),
    paste0(
      scales::number(
        optimized_generalization$RMSE_Gap_Pct,
        accuracy = 0.01
      ),
      "%"
    ),
    scales::dollar(
      optimized_testing$Mean_Residual,
      accuracy = 0.01
    ),
    paste0(
      scales::number(
        optimized_iteration_reduction,
        accuracy = 0.01
      ),
      "%"
    ),
    paste0(
      sum(hypothesis_evaluation$Supported),
      " of ",
      nrow(hypothesis_evaluation)
    )
  )
)

readr::write_csv(
  evaluation_research_summary,
  "results/evaluation_research_summary.csv"
)

readr::write_csv(
  evaluation_export_summary,
  "results/evaluation_export_summary.csv"
)

readr::write_csv(
  csv_export_validation,
  "results/evaluation_csv_export_validation.csv"
)

readr::write_csv(
  visual_export_validation,
  "results/evaluation_visual_export_validation.csv"
)


# 24. Research Limitations ------------------------------------
#
# 24A. Synthetic Data and External Validity
#
# The dataset represents synthetic employee observations.
# Predictive performance therefore reflects relationships
# within the simulated data-generating process and should
# not be generalized directly to real organizations.
#
# 24B. Single Training and Testing Partition
#
# Evaluation is based on one established 80/20 partition.
# Repeated resampling or external validation would provide
# stronger evidence of predictive stability.
#
# 24C. Descriptive Evaluation Thresholds
#
# The numerical agreement, predictive equivalence, and
# generalization thresholds were established as operational
# research criteria. They do not constitute formal
# equivalence tests or industry-specific accuracy standards.
#
# 24D. Model Specification
#
# Gradient descent and OLS estimate the same linear model.
# Consequently, improved computational efficiency does not
# independently improve the model's representational capacity.
# Nonlinear relationships and omitted predictors may remain
# sources of prediction error.
#
# 24E. Compensation Interpretation
#
# Estimated coefficients describe conditional associations
# within the synthetic dataset. They should not be interpreted
# as causal effects or used independently to determine actual
# employee compensation.
#
# 24F. Early Stopping
#
# The stopping criterion depends on the training OLS
# benchmark. This research demonstrates numerical efficiency
# under controlled conditions rather than a universally
# applicable optimization procedure.
#
# 24G. Occupational Comparisons
#
# Occupational residual comparisons are descriptive.
# Differences may reflect sample size, response variability,
# omitted predictors, or model misspecification. They do not
# independently establish compensation inequity or fairness.


# 25. Display Final Evaluation Summary ------------------------

cat("\n")
cat("====================================================\n")
cat("MODEL EVALUATION AND VALIDATION COMPLETE\n")
cat("====================================================\n")

cat("\nResearch Findings:\n\n")

print(
  evaluation_research_summary,
  n = Inf,
  width = Inf
)

cat("\nResearch Hypotheses:\n\n")

print(
  hypothesis_evaluation %>%
    select(
      Hypothesis,
      Objective,
      Observed_Result,
      Conclusion
    ),
  n = Inf,
  width = Inf
)

cat("\nAnalytical Validation:\n\n")

print(
  evaluation_validation,
  n = Inf,
  width = Inf
)

cat("\nExport Summary:\n\n")

print(
  evaluation_export_summary,
  n = Inf,
  width = Inf
)

cat(
  "\nAll model evaluation procedures completed successfully.\n"
)

# ============================================================
# End of Script 09
# ============================================================
