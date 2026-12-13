# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 08_optimization_refinement.R
# Purpose: Evaluate optimization refinement through theoretically
#          optimal learning rates and early stopping
# ============================================================


# 1. Research Objective --------------------------------------
#
# Findings from the previous experimental phase demonstrated
# that feature standardization and appropriate learning rate
# selection substantially improved the convergence efficiency
# of batch gradient descent.
#
# Of the 12 experimental configurations evaluated, the
# standardized representation with a learning rate of 0.5
# demonstrated the greatest convergence efficiency, satisfying
# the established convergence criterion within 37 iterations.
#
# Relative to the original standardized configuration with
# a learning rate of 0.01, this represented a 98.06%
# reduction in the iterations required to satisfy the
# convergence criterion.
#
# However, all successfully executed configurations were
# allocated 5,000 iterations, regardless of when the
# convergence criterion was satisfied.
#
# As such, this phase seeks to determine whether the
# implementation of an early stopping mechanism can reduce
# computational requirements while maintaining optimization
# quality within an established numerical tolerance.
#
# Furthermore, the theoretically optimal fixed learning
# rate will be evaluated to determine whether the findings
# from eigenvalue analysis translate into improved
# empirical convergence efficiency.


# 2. Load Previous Experimental Results ----------------------

source("scripts/07_learning_rate_experimentation.R")


# 3. Establish Optimization Parameters -----------------------
#
# Optimization parameters were derived from the theoretical
# and empirical findings established during the previous
# experimental phase.
#
# The original iteration allocation and convergence
# tolerance were retained to facilitate consistent
# comparisons across experimental configurations.

max_iterations <- 5000

original_learning_rate <- 0.01

best_experimental_rate <- convergence_ranking %>%
  filter(Scaling == "Scaled") %>%
  slice_min(
    Iterations_to_Tolerance,
    n = 1,
    with_ties = FALSE
  ) %>%
  pull(Learning_Rate)

optimal_learning_rate <- stability_summary %>%
  filter(Scaling == "Scaled") %>%
  pull(Optimal_Fixed_Learning_Rate)

max_stable_learning_rate <- stability_summary %>%
  filter(Scaling == "Scaled") %>%
  pull(Max_Stable_Learning_Rate)

target_mse <- ols_mse * (1 + convergence_tolerance)

target_rmse <- sqrt(target_mse)


# 3A. Validate Optimization Parameters -----------------------
#
# Parameter validation was conducted to ensure that the
# selected learning rates fall within the theoretically
# established stability interval for the standardized
# design matrix.

selected_learning_rates <- c(
  original_learning_rate,
  best_experimental_rate,
  optimal_learning_rate
)

stopifnot(
  length(best_experimental_rate) == 1,
  length(optimal_learning_rate) == 1,
  length(max_stable_learning_rate) == 1,
  all(is.finite(selected_learning_rates)),
  all(selected_learning_rates > 0),
  all(
    selected_learning_rates <
      max_stable_learning_rate
  ),
  is.finite(ols_mse),
  ols_mse > 0,
  convergence_tolerance > 0,
  target_mse > ols_mse
)


# 3B. Summarize Optimization Parameters ----------------------

optimization_parameters <- tibble(
  Parameter = c(
    "Original Learning Rate",
    "Best Experimental Learning Rate",
    "Theoretically Optimal Learning Rate",
    "Maximum Stable Learning Rate",
    "Maximum Iterations",
    "Convergence Tolerance (%)",
    "OLS Minimum MSE",
    "OLS Minimum RMSE",
    "Target MSE",
    "Target RMSE"
  ),
  Value = c(
    original_learning_rate,
    best_experimental_rate,
    optimal_learning_rate,
    max_stable_learning_rate,
    max_iterations,
    convergence_tolerance * 100,
    ols_mse,
    sqrt(ols_mse),
    target_mse,
    target_rmse
  )
)

print(
  optimization_parameters,
  n = Inf,
  width = Inf
)


# 4. Establish Research Hypotheses ---------------------------
#
# H1: The theoretically optimal fixed learning rate will
#     demonstrate comparable or greater convergence
#     efficiency than the best experimentally identified
#     learning rate.
#
# H2: The implementation of early stopping will substantially
#     reduce the number of executed iterations relative to
#     comparable fixed-iteration configurations.
#
# H3: Configurations employing early stopping will produce
#     training MSE values within the established numerical
#     tolerance of the ordinary least squares minimum.
#
# H4: Configurations employing early stopping will demonstrate
#     lower computational runtime relative to comparable
#     fixed-iteration configurations.
#
# These hypotheses will be evaluated through controlled
# computational experimentation using the standardized
# training design matrix.
#
# The testing dataset will remain excluded from the
# optimization refinement process to preserve its role
# in subsequent predictive performance assessment.

# 5. Develop Enhanced Gradient Descent Function --------------
#
# An enhanced batch gradient descent function was developed
# to incorporate an optional early stopping mechanism while
# preserving the mathematical framework of the original
# implementation.
#
# Following each coefficient update, the mean squared error
# was calculated and compared against the predetermined
# convergence threshold.
#
# When early stopping is enabled, optimization terminates
# upon satisfying the established convergence criterion
# rather than continuing through the entire iteration
# allocation.
#
# Additional diagnostic information was incorporated to
# facilitate the assessment of optimization efficiency,
# numerical stability, and convergence behavior.
#
# The original gradient descent function was retained to
# preserve reproducibility and facilitate comparisons
# between the original and enhanced implementations.


gradient_descent_refined <- function(
    X,
    y,
    learning_rate = 0.01,
    iterations = 5000,
    early_stopping = FALSE,
    target_mse = NULL
) {
  
  # 5A. Validate Function Inputs -----------------------------
  
  stopifnot(
    is.matrix(X),
    is.numeric(X),
    is.numeric(y),
    nrow(X) == length(y),
    nrow(X) > 0,
    ncol(X) > 0,
    all(is.finite(X)),
    all(is.finite(y)),
    length(learning_rate) == 1,
    is.finite(learning_rate),
    learning_rate > 0,
    length(iterations) == 1,
    is.finite(iterations),
    iterations >= 1,
    iterations == floor(iterations),
    is.logical(early_stopping),
    length(early_stopping) == 1,
    !is.na(early_stopping)
  )
  
  if (early_stopping) {
    
    stopifnot(
      length(target_mse) == 1,
      is.finite(target_mse),
      target_mse >= 0
    )
  }
  
  
  # 5B. Initialize Optimization Parameters -------------------
  
  n <- nrow(X)
  
  p <- ncol(X)
  
  coefficients <- rep(0, p)
  
  names(coefficients) <- colnames(X)
  
  cost_history <- numeric(iterations + 1)
  
  iterations_completed <- 0L
  
  stopping_reason <- "Maximum Iterations"
  
  
  # 5C. Calculate Initial Mean Squared Error -----------------
  
  predictions <- drop(X %*% coefficients)
  
  residuals <- predictions - y
  
  cost_history[1] <- mean(residuals^2)
  
  
  # 5D. Conduct Batch Gradient Descent -----------------------
  
  if (
    early_stopping &&
    cost_history[1] <= target_mse
  ) {
    
    stopping_reason <- "Convergence Tolerance"
    
  } else {
    
    for (i in seq_len(iterations)) {
      
      # Calculate the gradient of the MSE cost function
      
      gradient <- (2 / n) *
        drop(crossprod(X, residuals))
      
      # Update regression coefficients
      
      coefficients <- coefficients -
        learning_rate * gradient
      
      # Generate updated predictions
      
      predictions <- drop(X %*% coefficients)
      
      # Calculate updated residuals
      
      residuals <- predictions - y
      
      # Calculate updated mean squared error
      
      current_mse <- mean(residuals^2)
      
      # Record optimization history
      
      cost_history[i + 1] <- current_mse
      
      iterations_completed <- i
      
      
      # 5E. Assess Numerical Stability -----------------------
      
      if (
        !is.finite(current_mse) ||
        any(!is.finite(coefficients))
      ) {
        
        stopping_reason <- "Numerical Divergence"
        
        break
      }
      
      
      # 5F. Assess Early Stopping Criterion ------------------
      
      if (
        early_stopping &&
        current_mse <= target_mse
      ) {
        
        stopping_reason <- "Convergence Tolerance"
        
        break
      }
    }
  }
  
  
  # 5G. Retain Observed Optimization History -----------------
  
  cost_history <- cost_history[
    seq_len(iterations_completed + 1)
  ]
  
  final_mse <- tail(cost_history, 1)
  
  final_rmse <- sqrt(final_mse)
  
  iterations_saved <- iterations -
    iterations_completed
  
  iteration_reduction_pct <- (
    iterations_saved / iterations
  ) * 100
  
  
  # 5H. Return Optimization Results --------------------------
  
  list(
    coefficients = coefficients,
    cost_history = cost_history,
    learning_rate = learning_rate,
    iterations = iterations,
    iterations_completed = iterations_completed,
    iterations_saved = iterations_saved,
    iteration_reduction_pct = iteration_reduction_pct,
    early_stopping = early_stopping,
    stopping_reason = stopping_reason,
    final_mse = final_mse,
    final_rmse = final_rmse
  )
}

# 6. Validate Enhanced Gradient Descent Function --------------
#
# Prior to conducting subsequent optimization experiments,
# the enhanced gradient descent function was evaluated
# using the original learning rate and iteration allocation.
#
# Early stopping was disabled to facilitate direct
# comparisons between the original and enhanced
# implementations.
#
# Validation was conducted by comparing regression
# coefficients, final mean squared error, and root mean
# squared error.
#
# Numerical equivalence was assessed using a relative
# tolerance of 1e-8 to accommodate minor differences
# attributable to floating-point arithmetic.


# 6A. Execute Original Gradient Descent ----------------------

original_baseline <- gradient_descent(
  X = X_train_scaled,
  y = y_train,
  learning_rate = original_learning_rate,
  iterations = max_iterations
)


# 6B. Execute Enhanced Gradient Descent ----------------------

refined_baseline <- gradient_descent_refined(
  X = X_train_scaled,
  y = y_train,
  learning_rate = original_learning_rate,
  iterations = max_iterations,
  early_stopping = FALSE
)


# 6C. Calculate Final Optimization Metrics -------------------
#
# Final MSE values were independently calculated from the
# resulting regression coefficients to ensure consistency
# regardless of how convergence histories were recorded
# within each implementation.

original_predictions <- drop(
  X_train_scaled %*%
    original_baseline$coefficients
)

refined_predictions <- drop(
  X_train_scaled %*%
    refined_baseline$coefficients
)

original_final_mse <- mean(
  (original_predictions - y_train)^2
)

refined_final_mse <- mean(
  (refined_predictions - y_train)^2
)


# 6D. Compare Optimization Results ---------------------------

baseline_verification <- tibble(
  Implementation = c(
    "Original",
    "Enhanced"
  ),
  Learning_Rate = c(
    original_baseline$learning_rate,
    refined_baseline$learning_rate
  ),
  Iterations = c(
    original_baseline$iterations,
    refined_baseline$iterations_completed
  ),
  Final_MSE = c(
    original_final_mse,
    refined_final_mse
  ),
  RMSE = sqrt(Final_MSE),
  OLS_Gap_Pct = (
    (Final_MSE - ols_mse) / ols_mse
  ) * 100
)

print(
  baseline_verification,
  width = Inf
)


# 6E. Compare Regression Coefficients ------------------------

coefficient_verification <- tibble(
  Feature = colnames(X_train_scaled),
  Original = as.numeric(
    original_baseline$coefficients
  ),
  Enhanced = as.numeric(
    refined_baseline$coefficients
  ),
  Absolute_Difference = abs(
    Original - Enhanced
  )
)

print(
  coefficient_verification,
  n = Inf,
  width = Inf
)


# 6F. Assess Numerical Equivalence ---------------------------

baseline_mse_difference <- abs(
  original_final_mse -
    refined_final_mse
)

max_coefficient_difference <- max(
  coefficient_verification$Absolute_Difference
)

mse_equivalent <- isTRUE(
  all.equal(
    original_final_mse,
    refined_final_mse,
    tolerance = 1e-8
  )
)

coefficients_equivalent <- isTRUE(
  all.equal(
    as.numeric(original_baseline$coefficients),
    as.numeric(refined_baseline$coefficients),
    tolerance = 1e-8
  )
)

validation_summary <- tibble(
  Validation = c(
    "Final MSE Equivalence",
    "Coefficient Equivalence",
    "Iteration Allocation",
    "Convergence History Length",
    "Final MSE Consistency",
    "Expected Stopping Reason"
  ),
  Passed = c(
    mse_equivalent,
    coefficients_equivalent,
    refined_baseline$iterations_completed ==
      max_iterations,
    length(refined_baseline$cost_history) ==
      max_iterations + 1,
    isTRUE(
      all.equal(
        refined_final_mse,
        refined_baseline$final_mse,
        tolerance = 1e-8
      )
    ),
    refined_baseline$stopping_reason ==
      "Maximum Iterations"
  )
)

print(
  validation_summary,
  n = Inf,
  width = Inf
)

cat(
  "\nAbsolute MSE Difference:",
  baseline_mse_difference,
  "\n"
)

cat(
  "Maximum Coefficient Difference:",
  max_coefficient_difference,
  "\n"
)

stopifnot(
  all(validation_summary$Passed)
)

cat(
  "\nEnhanced gradient descent validation successful.\n"
)

# 7. Conduct Preliminary Early Stopping Assessment ------------
#
# Following successful validation of the enhanced gradient
# descent implementation, a preliminary assessment was
# conducted to evaluate the effectiveness of early stopping.
#
# Two learning rate configurations were selected based on
# the theoretical and empirical findings established during
# the previous experimental phase.
#
# The first configuration employs the best experimentally
# identified learning rate of 0.5, while the second employs
# the theoretically optimal fixed learning rate derived
# from the eigenvalues of the standardized Hessian matrix.
#
# Both configurations utilize identical training data,
# coefficient initialization, maximum iteration allocations,
# and convergence thresholds.
#
# This controlled comparison facilitates an assessment of
# whether the theoretically optimal learning rate provides
# greater empirical convergence efficiency under the
# established MSE-based stopping criterion.


# 7A. Evaluate Best Experimental Learning Rate ---------------

experimental_early_stop <- gradient_descent_refined(
  X = X_train_scaled,
  y = y_train,
  learning_rate = best_experimental_rate,
  iterations = max_iterations,
  early_stopping = TRUE,
  target_mse = target_mse
)


# 7B. Evaluate Theoretically Optimal Learning Rate ------------

theoretical_early_stop <- gradient_descent_refined(
  X = X_train_scaled,
  y = y_train,
  learning_rate = optimal_learning_rate,
  iterations = max_iterations,
  early_stopping = TRUE,
  target_mse = target_mse
)


# 7C. Summarize Preliminary Optimization Results --------------
#
# Optimization performance was assessed according to the
# number of executed iterations, final MSE, training RMSE,
# and percentage difference relative to the OLS minimum.
#
# The number and percentage of avoided iterations were
# calculated relative to the original allocation of
# 5,000 iterations.

preliminary_results <- tibble(
  Configuration = c(
    "Experimental Optimized",
    "Theoretical Optimized"
  ),
  Learning_Rate = c(
    experimental_early_stop$learning_rate,
    theoretical_early_stop$learning_rate
  ),
  Iterations_Completed = c(
    experimental_early_stop$iterations_completed,
    theoretical_early_stop$iterations_completed
  ),
  Iterations_Saved = c(
    experimental_early_stop$iterations_saved,
    theoretical_early_stop$iterations_saved
  ),
  Iteration_Reduction_Pct = c(
    experimental_early_stop$iteration_reduction_pct,
    theoretical_early_stop$iteration_reduction_pct
  ),
  Final_MSE = c(
    experimental_early_stop$final_mse,
    theoretical_early_stop$final_mse
  ),
  RMSE = sqrt(Final_MSE),
  OLS_Gap_Pct = (
    (Final_MSE - ols_mse) / ols_mse
  ) * 100,
  RMSE_Difference = RMSE - ols_rmse,
  Stopping_Reason = c(
    experimental_early_stop$stopping_reason,
    theoretical_early_stop$stopping_reason
  )
)

print(
  preliminary_results,
  n = Inf,
  width = Inf
)


# 7D. Validate Early Stopping Behavior -----------------------
#
# Validation was conducted to determine whether each
# configuration terminated upon satisfying the established
# convergence criterion.
#
# Additionally, the preceding iteration was examined to
# verify that optimization terminated at the first
# recorded occurrence of convergence rather than continuing
# beyond the required threshold.


validate_early_stopping <- function(model, target_mse) {
  
  previous_mse <- if (
    model$iterations_completed > 0
  ) {
    
    model$cost_history[
      length(model$cost_history) - 1
    ]
    
  } else {
    
    NA_real_
  }
  
  tibble(
    Learning_Rate = model$learning_rate,
    
    Tolerance_Satisfied =
      is.finite(model$final_mse) &&
      model$final_mse <= target_mse,
    
    First_Tolerance_Occurrence =
      all(
        head(model$cost_history, -1) > target_mse
      ) &&
      model$final_mse <= target_mse,
    
    Iterations_Below_Maximum =
      model$iterations_completed < model$iterations,
    
    Correct_Stopping_Reason =
      model$stopping_reason ==
      "Convergence Tolerance",
    
    History_Length_Valid =
      length(model$cost_history) ==
      model$iterations_completed + 1,
    
    Previous_MSE = previous_mse,
    
    Final_MSE = model$final_mse,
    
    Target_MSE = target_mse
  )
}


early_stopping_validation <- bind_rows(
  validate_early_stopping(
    experimental_early_stop,
    target_mse
  ),
  validate_early_stopping(
    theoretical_early_stop,
    target_mse
  )
) %>%
  mutate(
    Configuration = c(
      "Experimental Optimized",
      "Theoretical Optimized"
    ),
    .before = 1
  )

print(
  early_stopping_validation,
  n = Inf,
  width = Inf
)


# 7E. Verify Preliminary Experimental Results ----------------

early_stopping_checks <- early_stopping_validation %>%
  select(
    Tolerance_Satisfied,
    First_Tolerance_Occurrence,
    Iterations_Below_Maximum,
    Correct_Stopping_Reason,
    History_Length_Valid
  )

stopifnot(
  all(as.matrix(early_stopping_checks))
)

cat(
  "\nEarly stopping validation successful.\n"
)


# 7F. Compare Relative Optimization Efficiency ---------------
#
# The relative efficiency of the theoretically optimal
# learning rate was assessed against the best experimentally
# identified learning rate.
#
# Positive iteration savings indicate that the theoretical
# configuration required fewer iterations, whereas negative
# values indicate greater efficiency for the experimental
# configuration.

relative_iterations_saved <-
  experimental_early_stop$iterations_completed -
  theoretical_early_stop$iterations_completed

relative_iteration_reduction_pct <- (
  relative_iterations_saved /
    experimental_early_stop$iterations_completed
) * 100

relative_efficiency <- tibble(
  Experimental_Iterations =
    experimental_early_stop$iterations_completed,
  
  Theoretical_Iterations =
    theoretical_early_stop$iterations_completed,
  
  Relative_Iterations_Saved =
    relative_iterations_saved,
  
  Relative_Iteration_Reduction_Pct =
    relative_iteration_reduction_pct,
  
  Experimental_RMSE =
    experimental_early_stop$final_rmse,
  
  Theoretical_RMSE =
    theoretical_early_stop$final_rmse,
  
  RMSE_Difference =
    Theoretical_RMSE - Experimental_RMSE
)

print(
  relative_efficiency,
  width = Inf
)

# 8. Conduct Comprehensive Optimization Experiment -----------
#
# Following the preliminary assessment of early stopping,
# a comprehensive optimization experiment was conducted
# to evaluate the independent and combined contributions
# of learning rate selection and early stopping.
#
# Five experimental configurations were established,
# incorporating the original learning rate, the best
# experimentally identified learning rate, and the
# theoretically optimal fixed learning rate.
#
# Both fixed-iteration and early stopping configurations
# were evaluated for the experimental and theoretical
# learning rates.
#
# All configurations employed identical training data,
# coefficient initialization, and maximum iteration
# allocations to maintain consistency throughout the
# experimental process.
#
# The testing dataset remained excluded from this phase
# of optimization refinement.


# 8A. Establish Experimental Configurations ------------------

optimization_configurations <- tibble(
  Configuration = c(
    "Original Baseline",
    "Experimental Baseline",
    "Experimental Optimized",
    "Theoretical Baseline",
    "Theoretical Optimized"
  ),
  
  Learning_Rate = c(
    original_learning_rate,
    best_experimental_rate,
    best_experimental_rate,
    optimal_learning_rate,
    optimal_learning_rate
  ),
  
  Early_Stopping = c(
    FALSE,
    FALSE,
    TRUE,
    FALSE,
    TRUE
  ),
  
  Maximum_Iterations = rep(
    max_iterations,
    5
  )
)

print(
  optimization_configurations,
  n = Inf,
  width = Inf
)


# 8B. Execute Experimental Configurations --------------------
#
# Each configuration was evaluated using the enhanced
# gradient descent function to maintain consistency
# across all experimental conditions.
#
# The resulting model objects were retained to facilitate
# subsequent coefficient comparisons, convergence analysis,
# and computational efficiency assessments.

optimization_models <- vector(
  "list",
  nrow(optimization_configurations)
)

names(optimization_models) <-
  optimization_configurations$Configuration

for (
  i in seq_len(
    nrow(optimization_configurations)
  )
) {
  
  configuration <- optimization_configurations[i, ]
  
  cat(
    "Running:",
    configuration$Configuration,
    "\n"
  )
  
  optimization_models[[i]] <-
    gradient_descent_refined(
      X = X_train_scaled,
      y = y_train,
      learning_rate = configuration$Learning_Rate,
      iterations = configuration$Maximum_Iterations,
      early_stopping = configuration$Early_Stopping,
      target_mse = target_mse
    )
}


# 8C. Develop Optimization Summary Function -----------------
#
# A standardized summary function was developed to
# extract comparable optimization metrics from each
# experimental configuration.
#
# A distinction was maintained between the iterations
# required to satisfy the convergence criterion and the
# total number of iterations actually executed.
#
# This distinction facilitates comparisons between
# fixed-iteration and early stopping configurations.

summarize_optimization <- function(
    model,
    configuration,
    ols_mse,
    target_mse
) {
  
  tolerance_indices <- which(
    is.finite(model$cost_history) &
      model$cost_history <= target_mse
  )
  
  iterations_to_tolerance <- if (
    length(tolerance_indices) > 0
  ) {
    
    tolerance_indices[1] - 1L
    
  } else {
    
    NA_integer_
  }
  
  tibble(
    Configuration = configuration,
    
    Learning_Rate = model$learning_rate,
    
    Early_Stopping = model$early_stopping,
    
    Maximum_Iterations = model$iterations,
    
    Iterations_to_Tolerance =
      iterations_to_tolerance,
    
    Iterations_Completed =
      model$iterations_completed,
    
    Iterations_Saved =
      model$iterations_saved,
    
    Iteration_Reduction_Pct =
      model$iteration_reduction_pct,
    
    Final_MSE = model$final_mse,
    
    RMSE = model$final_rmse,
    
    OLS_Gap_Pct = (
      (model$final_mse - ols_mse) /
        ols_mse
    ) * 100,
    
    RMSE_Difference =
      model$final_rmse - sqrt(ols_mse),
    
    Tolerance_Satisfied =
      is.finite(model$final_mse) &&
      model$final_mse <= target_mse,
    
    Stopping_Reason =
      model$stopping_reason
  )
}


# 8D. Summarize Comprehensive Experimental Results -----------

optimization_summary <- bind_rows(
  lapply(
    names(optimization_models),
    function(configuration) {
      
      summarize_optimization(
        model = optimization_models[[configuration]],
        configuration = configuration,
        ols_mse = ols_mse,
        target_mse = target_mse
      )
    }
  )
)

print(
  optimization_summary,
  n = Inf,
  width = Inf
)


# 8E. Validate Comprehensive Experimental Results ------------
#
# Validation was conducted to ensure that all five
# experimental configurations satisfied the established
# convergence criterion.
#
# Fixed-iteration configurations were expected to execute
# the entire iteration allocation, whereas configurations
# employing early stopping were expected to terminate
# upon satisfying the convergence criterion.

optimization_validation <- optimization_summary %>%
  mutate(
    Expected_Iteration_Behavior = if_else(
      Early_Stopping,
      Iterations_Completed < Maximum_Iterations,
      Iterations_Completed == Maximum_Iterations
    ),
    
    Expected_Stopping_Reason = if_else(
      Early_Stopping,
      Stopping_Reason == "Convergence Tolerance",
      Stopping_Reason == "Maximum Iterations"
    ),
    
    Iteration_Accounting_Valid =
      Iterations_Completed + Iterations_Saved ==
      Maximum_Iterations,
    
    Tolerance_Iteration_Valid = if_else(
      Early_Stopping,
      Iterations_to_Tolerance ==
        Iterations_Completed,
      Iterations_to_Tolerance <=
        Iterations_Completed
    ),
    
    Validation_Passed =
      Tolerance_Satisfied &
      Expected_Iteration_Behavior &
      Expected_Stopping_Reason &
      Iteration_Accounting_Valid &
      Tolerance_Iteration_Valid
  ) %>%
  select(
    Configuration,
    Tolerance_Satisfied,
    Expected_Iteration_Behavior,
    Expected_Stopping_Reason,
    Iteration_Accounting_Valid,
    Tolerance_Iteration_Valid,
    Validation_Passed
  )

print(
  optimization_validation,
  n = Inf,
  width = Inf
)

stopifnot(
  nrow(optimization_summary) == 5,
  all(optimization_validation$Validation_Passed)
)

cat(
  "\nComprehensive optimization validation successful.\n"
)


# 8F. Construct Comprehensive Convergence History ------------
#
# Convergence histories were consolidated into a unified
# data structure to facilitate subsequent visualization
# and comparisons of optimization behavior.
#
# Iteration zero represents the initial MSE prior to
# the first coefficient update.

optimization_history <- bind_rows(
  lapply(
    names(optimization_models),
    function(configuration) {
      
      model <- optimization_models[[configuration]]
      
      tibble(
        Configuration = configuration,
        
        Learning_Rate = model$learning_rate,
        
        Early_Stopping = model$early_stopping,
        
        Iteration = seq_along(
          model$cost_history
        ) - 1L,
        
        Cost = model$cost_history,
        
        OLS_Gap_Pct = (
          (Cost - ols_mse) / ols_mse
        ) * 100
      )
    }
  )
)


# 8G. Verify Convergence History -----------------------------

history_verification <- optimization_history %>%
  group_by(Configuration) %>%
  summarize(
    Recorded_Observations = n(),
    
    Initial_Iteration = min(Iteration),
    
    Final_Iteration = max(Iteration),
    
    Initial_MSE = first(Cost),
    
    Final_MSE = last(Cost),
    
    .groups = "drop"
  ) %>%
  left_join(
    optimization_summary %>%
      select(
        Configuration,
        Iterations_Completed
      ),
    by = "Configuration"
  ) %>%
  mutate(
    History_Valid =
      Initial_Iteration == 0 &
      Final_Iteration == Iterations_Completed &
      Recorded_Observations ==
      Iterations_Completed + 1
  )

print(
  history_verification,
  n = Inf,
  width = Inf
)

stopifnot(
  all(history_verification$History_Valid)
)

cat(
  "\nComprehensive convergence history verified.\n"
)

# 9. Conduct Repeated Runtime Benchmarking --------------------
#
# Although the preceding experimental findings demonstrated
# substantial reductions in the number of executed
# iterations, iteration savings do not necessarily translate
# into equivalent reductions in computational runtime.
#
# Computational overhead associated with function
# initialization, input validation, memory allocation,
# garbage collection, and operating system activity may
# influence observed execution times.
#
# As such, repeated runtime benchmarking was conducted to
# assess the computational efficiency of each experimental
# configuration under consistent conditions.
#
# Each configuration was evaluated across 30 repetitions,
# resulting in 150 measured executions.
#
# Execution order was randomized across all measured
# executions to reduce systematic timing differences
# associated with execution sequence.
#
# A single benchmarking call was employed to improve
# measurement consistency and reduce repeated overhead
# calibration.
#
# Median runtime was selected as the primary measure of
# computational efficiency due to its relative robustness
# to unusually high or low runtime observations.


# 9A. Load Benchmarking Library ------------------------------

library(microbenchmark)


# 9B. Establish Benchmarking Parameters ----------------------

benchmark_repetitions <- 30

benchmark_seed <- 42

set.seed(benchmark_seed)

benchmark_parameters <- tibble(
  Parameter = c(
    "Experimental Configurations",
    "Repetitions per Configuration",
    "Total Measured Executions",
    "Random Seed"
  ),
  Value = c(
    nrow(optimization_configurations),
    benchmark_repetitions,
    nrow(optimization_configurations) *
      benchmark_repetitions,
    benchmark_seed
  )
)

print(
  benchmark_parameters,
  n = Inf,
  width = Inf
)


# 9C. Conduct Preliminary Warm-Up Executions -----------------
#
# Each experimental configuration was executed prior to
# formal runtime benchmarking to reduce potential effects
# associated with initial function evaluation.
#
# These preliminary executions were excluded from the
# subsequent runtime analysis.

for (
  i in seq_len(
    nrow(optimization_configurations)
  )
) {
  
  configuration <- optimization_configurations[i, ]
  
  invisible(
    gradient_descent_refined(
      X = X_train_scaled,
      y = y_train,
      learning_rate = configuration$Learning_Rate,
      iterations = configuration$Maximum_Iterations,
      early_stopping = configuration$Early_Stopping,
      target_mse = target_mse
    )
  )
}

invisible(gc())

cat(
  "\nPreliminary warm-up executions completed.\n"
)


# 9D. Conduct Repeated Runtime Benchmarking ------------------
#
# Each configuration was evaluated using the same enhanced
# gradient descent function, standardized training data,
# coefficient initialization, and maximum iteration
# allocation.
#
# A single benchmarking call was employed to reduce
# repeated measurement overhead calibration and improve
# consistency across experimental configurations.
#
# Each configuration was evaluated across 30 repetitions,
# with execution order randomized across the complete
# benchmarking experiment.
#
# Internal benchmarking warm-up iterations were enabled
# to facilitate measurement overhead estimation.
#
# Timing measurements include function initialization,
# input validation, coefficient updates, convergence
# assessment, and construction of the returned model object.
#
# Runtime measurements were recorded in nanoseconds and
# subsequently converted into milliseconds for
# interpretation.


set.seed(benchmark_seed)

benchmark_timing <- microbenchmark(
  
  "Original Baseline" = gradient_descent_refined(
    X = X_train_scaled,
    y = y_train,
    learning_rate = original_learning_rate,
    iterations = max_iterations,
    early_stopping = FALSE,
    target_mse = target_mse
  ),
  
  "Experimental Baseline" = gradient_descent_refined(
    X = X_train_scaled,
    y = y_train,
    learning_rate = best_experimental_rate,
    iterations = max_iterations,
    early_stopping = FALSE,
    target_mse = target_mse
  ),
  
  "Experimental Optimized" = gradient_descent_refined(
    X = X_train_scaled,
    y = y_train,
    learning_rate = best_experimental_rate,
    iterations = max_iterations,
    early_stopping = TRUE,
    target_mse = target_mse
  ),
  
  "Theoretical Baseline" = gradient_descent_refined(
    X = X_train_scaled,
    y = y_train,
    learning_rate = optimal_learning_rate,
    iterations = max_iterations,
    early_stopping = FALSE,
    target_mse = target_mse
  ),
  
  "Theoretical Optimized" = gradient_descent_refined(
    X = X_train_scaled,
    y = y_train,
    learning_rate = optimal_learning_rate,
    iterations = max_iterations,
    early_stopping = TRUE,
    target_mse = target_mse
  ),
  
  times = benchmark_repetitions,
  
  control = list(
    order = "random",
    warmup = 100L
  )
)


# Convert benchmarking results into a standardized
# data structure for subsequent statistical analysis.

runtime_results <- as_tibble(
  as.data.frame(benchmark_timing)
) %>%
  transmute(
    Configuration = as.character(expr),
    
    Execution_Position = row_number(),
    
    Runtime_Nanoseconds = time,
    
    Runtime_Milliseconds = time / 1e6
  ) %>%
  group_by(Configuration) %>%
  mutate(
    Repetition = row_number()
  ) %>%
  ungroup() %>%
  select(
    Configuration,
    Repetition,
    Execution_Position,
    Runtime_Nanoseconds,
    Runtime_Milliseconds
  )


cat(
  "\nRepeated runtime benchmarking completed.\n"
)

print(
  runtime_results,
  n = 10,
  width = Inf
)


# 9E. Summarize Computational Runtime ------------------------
#
# Runtime distributions were summarized using measures
# of central tendency and dispersion.
#
# Median runtime was retained as the primary measure
# of computational efficiency, while additional
# descriptive statistics were calculated to assess
# variability across repeated executions.

runtime_summary <- runtime_results %>%
  group_by(Configuration) %>%
  summarize(
    Repetitions = n(),
    
    Mean_Runtime_MS = mean(
      Runtime_Milliseconds
    ),
    
    Median_Runtime_MS = median(
      Runtime_Milliseconds
    ),
    
    SD_Runtime_MS = sd(
      Runtime_Milliseconds
    ),
    
    Q1_Runtime_MS = quantile(
      Runtime_Milliseconds,
      probs = 0.25
    ),
    
    Q3_Runtime_MS = quantile(
      Runtime_Milliseconds,
      probs = 0.75
    ),
    
    IQR_Runtime_MS = IQR(
      Runtime_Milliseconds
    ),
    
    Minimum_Runtime_MS = min(
      Runtime_Milliseconds
    ),
    
    Maximum_Runtime_MS = max(
      Runtime_Milliseconds
    ),
    
    CV_Runtime_Pct = (
      SD_Runtime_MS / Mean_Runtime_MS
    ) * 100,
    
    .groups = "drop"
  ) %>%
  left_join(
    optimization_configurations,
    by = "Configuration"
  ) %>%
  arrange(Median_Runtime_MS)

print(
  runtime_summary,
  n = Inf,
  width = Inf
)


# 9F. Validate Runtime Benchmarking Results ------------------
#
# Validation was conducted to ensure that each
# experimental configuration was evaluated across the
# predetermined number of repetitions.
#
# Runtime measurements were also assessed for missing,
# non-finite, or non-positive observations.

runtime_validation <- runtime_results %>%
  group_by(Configuration) %>%
  summarize(
    Observations = n(),
    
    Expected_Observations =
      benchmark_repetitions,
    
    Repetition_Count_Valid =
      Observations == Expected_Observations,
    
    Unique_Repetitions_Valid =
      n_distinct(Repetition) ==
      benchmark_repetitions,
    
    Missing_Values =
      sum(is.na(Runtime_Milliseconds)),
    
    Non_Finite_Values =
      sum(!is.finite(Runtime_Milliseconds)),
    
    Non_Positive_Values =
      sum(Runtime_Milliseconds <= 0, na.rm = TRUE),
    
    Validation_Passed =
      Repetition_Count_Valid &
      Unique_Repetitions_Valid &
      Missing_Values == 0 &
      Non_Finite_Values == 0 &
      Non_Positive_Values == 0,
    
    .groups = "drop"
  )

print(
  runtime_validation,
  n = Inf,
  width = Inf
)

stopifnot(
  nrow(runtime_results) ==
    benchmark_repetitions *
    nrow(optimization_configurations),
  
  nrow(runtime_validation) ==
    nrow(optimization_configurations),
  
  all(runtime_validation$Validation_Passed)
)

cat(
  "\nRuntime benchmarking validation successful.\n"
)


# 9G. Assess Relative Computational Efficiency --------------
#
# Relative computational efficiency was assessed using
# median runtime measurements.
#
# Each configuration was compared against the original
# baseline to determine the proportional reduction
# in computational runtime and corresponding speedup.
#
# A speedup greater than one indicates faster execution
# relative to the original baseline.

original_baseline_runtime <- runtime_summary %>%
  filter(
    Configuration == "Original Baseline"
  ) %>%
  pull(Median_Runtime_MS)

runtime_efficiency <- runtime_summary %>%
  mutate(
    Baseline_Runtime_MS =
      original_baseline_runtime,
    
    Runtime_Saved_MS =
      Baseline_Runtime_MS - Median_Runtime_MS,
    
    Runtime_Reduction_Pct = (
      1 -
        Median_Runtime_MS / Baseline_Runtime_MS
    ) * 100,
    
    Speedup_Factor =
      Baseline_Runtime_MS / Median_Runtime_MS
  ) %>%
  select(
    Configuration,
    Learning_Rate,
    Early_Stopping,
    Median_Runtime_MS,
    Baseline_Runtime_MS,
    Runtime_Saved_MS,
    Runtime_Reduction_Pct,
    Speedup_Factor
  ) %>%
  arrange(desc(Speedup_Factor))

print(
  runtime_efficiency,
  n = Inf,
  width = Inf
)


# 9H. Record Computational Environment -----------------------
#
# Information regarding the computational environment
# was retained to facilitate transparency and
# reproducibility.
#
# Runtime measurements are dependent upon hardware,
# software versions, and operating system conditions.
#
# Consequently, the observed runtime measurements should
# be interpreted as environment-specific findings rather
# than universally applicable computational benchmarks.

benchmark_environment <- tibble(
  Component = c(
    "R Version",
    "Operating System",
    "Architecture",
    "Microbenchmark Version",
    "Logical CPU Cores",
    "Benchmark Repetitions"
  ),
  Value = c(
    R.version.string,
    Sys.info()[["sysname"]],
    R.version$arch,
    as.character(
      packageVersion("microbenchmark")
    ),
    as.character(
      parallel::detectCores()
    ),
    as.character(
      benchmark_repetitions
    )
  )
)

print(
  benchmark_environment,
  n = Inf,
  width = Inf
)

# 10. Assess Comprehensive Optimization Efficiency -----------
#
# Following the completion of the convergence experiments
# and repeated runtime benchmarking, a comprehensive
# optimization efficiency assessment was conducted.
#
# Experimental findings were consolidated to evaluate
# convergence efficiency, computational efficiency,
# and numerical solution quality.
#
# A distinction was maintained between the iterations
# required to satisfy the convergence criterion and
# the total number of iterations actually executed.
#
# Additionally, computational speedup was evaluated
# independently of iteration reduction to account for
# potential differences between theoretical computational
# savings and observed runtime performance.
#
# All comparisons remained restricted to the standardized
# training dataset. The testing dataset was excluded
# from optimization refinement.


# 10A. Consolidate Optimization and Runtime Results ----------

comprehensive_efficiency <- optimization_summary %>%
  left_join(
    runtime_efficiency %>%
      select(
        Configuration,
        Median_Runtime_MS,
        Runtime_Saved_MS,
        Runtime_Reduction_Pct,
        Speedup_Factor
      ),
    by = "Configuration"
  ) %>%
  left_join(
    runtime_summary %>%
      select(
        Configuration,
        Mean_Runtime_MS,
        SD_Runtime_MS,
        IQR_Runtime_MS,
        CV_Runtime_Pct
      ),
    by = "Configuration"
  )

print(
  comprehensive_efficiency,
  n = Inf,
  width = Inf
)


# 10B. Establish Original Baseline Reference -----------------
#
# The original fixed-iteration configuration was retained
# as the primary reference for evaluating improvements
# in convergence and computational efficiency.

baseline_reference <- comprehensive_efficiency %>%
  filter(
    Configuration == "Original Baseline"
  )

stopifnot(
  nrow(baseline_reference) == 1
)

print(
  baseline_reference,
  width = Inf
)


# 10C. Quantify Relative Convergence Efficiency --------------
#
# Convergence efficiency was evaluated according to the
# number of iterations required to satisfy the established
# MSE tolerance.
#
# Convergence acceleration was distinguished from
# executed iteration reduction because fixed-iteration
# configurations continue executing after satisfying
# the convergence criterion.

comprehensive_efficiency <- comprehensive_efficiency %>%
  mutate(
    Convergence_Iterations_Saved =
      baseline_reference$Iterations_to_Tolerance -
      Iterations_to_Tolerance,
    
    Convergence_Reduction_Pct = (
      1 -
        Iterations_to_Tolerance /
        baseline_reference$Iterations_to_Tolerance
    ) * 100,
    
    Convergence_Speedup_Factor =
      baseline_reference$Iterations_to_Tolerance /
      Iterations_to_Tolerance,
    
    Executed_Iteration_Speedup_Factor =
      baseline_reference$Iterations_Completed /
      Iterations_Completed
  )


# 10D. Quantify Numerical Solution Quality -------------------
#
# Numerical solution quality was evaluated relative
# to the OLS minimum MSE and corresponding RMSE.
#
# Relative RMSE increases were calculated to quantify
# the numerical trade-off associated with terminating
# optimization before reaching the OLS minimum.

comprehensive_efficiency <- comprehensive_efficiency %>%
  mutate(
    RMSE_Increase_Pct = (
      (RMSE - ols_rmse) /
        ols_rmse
    ) * 100,
    
    Remaining_Tolerance_Pct =
      convergence_tolerance * 100 -
      OLS_Gap_Pct
  )


# 10E. Compare Iteration and Runtime Savings -----------------
#
# Observed computational speedup was compared against
# executed iteration speedup to evaluate the extent
# to which reductions in coefficient updates translated
# into actual runtime improvements.
#
# The resulting ratio represents observed runtime
# speedup relative to iteration-based speedup.
#
# Values below one indicate that runtime improvements
# were proportionally smaller than iteration reductions
# would suggest.

comprehensive_efficiency <- comprehensive_efficiency %>%
  mutate(
    Speedup_Realization_Pct = (
      Speedup_Factor /
        Executed_Iteration_Speedup_Factor
    ) * 100,
    
    Runtime_Iteration_Reduction_Gap =
      Iteration_Reduction_Pct -
      Runtime_Reduction_Pct
  )


# 10F. Construct Comprehensive Efficiency Scorecard ----------

optimization_scorecard <- comprehensive_efficiency %>%
  select(
    Configuration,
    Learning_Rate,
    Early_Stopping,
    Iterations_to_Tolerance,
    Iterations_Completed,
    Convergence_Reduction_Pct,
    Iteration_Reduction_Pct,
    Median_Runtime_MS,
    Runtime_Reduction_Pct,
    Speedup_Factor,
    Final_MSE,
    RMSE,
    OLS_Gap_Pct,
    RMSE_Difference,
    RMSE_Increase_Pct,
    Tolerance_Satisfied
  ) %>%
  arrange(
    Median_Runtime_MS
  )

print(
  optimization_scorecard,
  n = Inf,
  width = Inf
)


# 10G. Assess Independent Contributions of Early Stopping ----
#
# To isolate the contribution of early stopping, each
# optimized configuration was compared against its
# corresponding fixed-iteration configuration.
#
# These comparisons maintained identical learning rates
# while varying the stopping mechanism.

compare_early_stopping <- function(
    baseline_name,
    optimized_name,
    results
) {
  
  baseline <- results %>%
    filter(
      Configuration == baseline_name
    )
  
  optimized <- results %>%
    filter(
      Configuration == optimized_name
    )
  
  stopifnot(
    nrow(baseline) == 1,
    nrow(optimized) == 1,
    baseline$Learning_Rate ==
      optimized$Learning_Rate
  )
  
  tibble(
    Learning_Rate = baseline$Learning_Rate,
    
    Baseline_Configuration = baseline_name,
    
    Optimized_Configuration = optimized_name,
    
    Baseline_Iterations =
      baseline$Iterations_Completed,
    
    Optimized_Iterations =
      optimized$Iterations_Completed,
    
    Iterations_Saved =
      Baseline_Iterations -
      Optimized_Iterations,
    
    Iteration_Reduction_Pct = (
      1 -
        Optimized_Iterations /
        Baseline_Iterations
    ) * 100,
    
    Baseline_Runtime_MS =
      baseline$Median_Runtime_MS,
    
    Optimized_Runtime_MS =
      optimized$Median_Runtime_MS,
    
    Runtime_Saved_MS =
      Baseline_Runtime_MS -
      Optimized_Runtime_MS,
    
    Runtime_Reduction_Pct = (
      1 -
        Optimized_Runtime_MS /
        Baseline_Runtime_MS
    ) * 100,
    
    Speedup_Factor =
      Baseline_Runtime_MS /
      Optimized_Runtime_MS,
    
    RMSE_Increase =
      optimized$RMSE -
      baseline$RMSE,
    
    Optimized_OLS_Gap_Pct =
      optimized$OLS_Gap_Pct,
    
    Tolerance_Satisfied =
      optimized$Tolerance_Satisfied
  )
}

early_stopping_contribution <- bind_rows(
  compare_early_stopping(
    baseline_name = "Experimental Baseline",
    optimized_name = "Experimental Optimized",
    results = comprehensive_efficiency
  ),
  
  compare_early_stopping(
    baseline_name = "Theoretical Baseline",
    optimized_name = "Theoretical Optimized",
    results = comprehensive_efficiency
  )
)

print(
  early_stopping_contribution,
  n = Inf,
  width = Inf
)


# 10H. Assess Learning Rate Contribution ---------------------
#
# The experimentally and theoretically optimized
# configurations were compared directly to evaluate
# the contribution of learning rate selection when
# early stopping was enabled for both configurations.

experimental_reference <- comprehensive_efficiency %>%
  filter(
    Configuration == "Experimental Optimized"
  )

theoretical_reference <- comprehensive_efficiency %>%
  filter(
    Configuration == "Theoretical Optimized"
  )

learning_rate_contribution <- tibble(
  Experimental_Learning_Rate =
    experimental_reference$Learning_Rate,
  
  Theoretical_Learning_Rate =
    theoretical_reference$Learning_Rate,
  
  Experimental_Iterations =
    experimental_reference$Iterations_Completed,
  
  Theoretical_Iterations =
    theoretical_reference$Iterations_Completed,
  
  Iterations_Saved =
    Experimental_Iterations -
    Theoretical_Iterations,
  
  Iteration_Reduction_Pct = (
    1 -
      Theoretical_Iterations /
      Experimental_Iterations
  ) * 100,
  
  Experimental_Runtime_MS =
    experimental_reference$Median_Runtime_MS,
  
  Theoretical_Runtime_MS =
    theoretical_reference$Median_Runtime_MS,
  
  Runtime_Saved_MS =
    Experimental_Runtime_MS -
    Theoretical_Runtime_MS,
  
  Runtime_Reduction_Pct = (
    1 -
      Theoretical_Runtime_MS /
      Experimental_Runtime_MS
  ) * 100,
  
  Speedup_Factor =
    Experimental_Runtime_MS /
    Theoretical_Runtime_MS,
  
  MSE_Difference =
    theoretical_reference$Final_MSE -
    experimental_reference$Final_MSE,
  
  RMSE_Difference =
    theoretical_reference$RMSE -
    experimental_reference$RMSE
)

print(
  learning_rate_contribution,
  n = Inf,
  width = Inf
)


# 10I. Identify Preferred Optimization Configuration --------
#
# The preferred configuration was selected according
# to the lowest observed median runtime among
# configurations satisfying the established convergence
# tolerance.
#
# This selection criterion prioritizes computational
# efficiency while maintaining acceptable numerical
# solution quality.

preferred_configuration <- comprehensive_efficiency %>%
  filter(
    Tolerance_Satisfied
  ) %>%
  slice_min(
    order_by = Median_Runtime_MS,
    n = 1,
    with_ties = FALSE
  )

preferred_configuration_summary <-
  preferred_configuration %>%
  select(
    Configuration,
    Learning_Rate,
    Iterations_to_Tolerance,
    Iterations_Completed,
    Iterations_Saved,
    Iteration_Reduction_Pct,
    Median_Runtime_MS,
    Runtime_Reduction_Pct,
    Speedup_Factor,
    Final_MSE,
    RMSE,
    OLS_Gap_Pct,
    RMSE_Difference
  )

print(
  preferred_configuration_summary,
  width = Inf
)


# 10J. Validate Comprehensive Efficiency Assessment ---------

efficiency_validation <- tibble(
  Validation = c(
    "Configuration Count",
    "Unique Configurations",
    "Complete Runtime Measurements",
    "Positive Runtime Measurements",
    "Convergence Tolerance Satisfied",
    "Iteration Accounting",
    "Baseline Runtime Speedup",
    "Preferred Configuration Identified",
    "Preferred Configuration Within Tolerance"
  ),
  
  Passed = c(
    nrow(comprehensive_efficiency) ==
      nrow(optimization_configurations),
    
    n_distinct(
      comprehensive_efficiency$Configuration
    ) == nrow(optimization_configurations),
    
    all(
      is.finite(
        comprehensive_efficiency$Median_Runtime_MS
      )
    ),
    
    all(
      comprehensive_efficiency$Median_Runtime_MS > 0
    ),
    
    all(
      comprehensive_efficiency$Tolerance_Satisfied
    ),
    
    all(
      comprehensive_efficiency$Iterations_Completed +
        comprehensive_efficiency$Iterations_Saved ==
        comprehensive_efficiency$Maximum_Iterations
    ),
    
    isTRUE(
      all.equal(
        baseline_reference$Speedup_Factor,
        1
      )
    ),
    
    nrow(preferred_configuration) == 1,
    
    all(
      preferred_configuration$Tolerance_Satisfied
    )
  )
)

print(
  efficiency_validation,
  n = Inf,
  width = Inf
)

stopifnot(
  all(efficiency_validation$Passed)
)

cat(
  "\nComprehensive efficiency assessment successful.\n"
)

# 11. Visualize Optimization Performance ---------------------
#
# A series of analytical visualizations was developed
# to communicate the comparative effects of learning
# rate selection and early stopping on convergence
# efficiency, computational runtime, and numerical
# solution quality.
#
# Consistent visual formatting was maintained throughout
# the analytical figures to facilitate interpretation
# and support subsequent research reporting.
#
# All visualizations were constructed exclusively from
# training-phase optimization and benchmarking results.


# 11.1 Establish Visualization Parameters --------------------

library(ggplot2)
library(scales)

optimization_colors <- c(
  "Original Baseline" = "#94A3B8",
  "Experimental Baseline" = "#457B9D",
  "Experimental Optimized" = "#217D87",
  "Theoretical Baseline" = "#B58A43",
  "Theoretical Optimized" = "#17324F"
)

configuration_order <- c(
  "Original Baseline",
  "Experimental Baseline",
  "Experimental Optimized",
  "Theoretical Baseline",
  "Theoretical Optimized"
)

optimization_theme <- theme_minimal(
  base_size = 12
) +
  theme(
    plot.title = element_text(
      face = "bold",
      size = 16,
      color = "#17324F"
    ),
    
    plot.subtitle = element_text(
      size = 11,
      color = "#475569",
      margin = margin(b = 15)
    ),
    
    plot.caption = element_text(
      size = 9,
      color = "#64748B",
      hjust = 0,
      margin = margin(t = 12)
    ),
    
    axis.title = element_text(
      face = "bold",
      color = "#17324F"
    ),
    
    axis.text = element_text(
      color = "#475569"
    ),
    
    panel.grid.minor = element_blank(),
    
    panel.grid.major = element_line(
      color = "#E2E8F0",
      linewidth = 0.4
    ),
    
    legend.position = "bottom",
    
    legend.title = element_blank(),
    
    plot.background = element_rect(
      fill = "white",
      color = NA
    ),
    
    panel.background = element_rect(
      fill = "white",
      color = NA
    ),
    
    plot.margin = margin(
      15, 20, 15, 15
    )
  )


# Establish consistent configuration ordering.

optimization_plot_data <-
  comprehensive_efficiency %>%
  mutate(
    Configuration = factor(
      Configuration,
      levels = configuration_order
    )
  )

runtime_plot_data <- runtime_results %>%
  mutate(
    Configuration = factor(
      Configuration,
      levels = configuration_order
    )
  )

dir.create(
  "figures",
  showWarnings = FALSE,
  recursive = TRUE
)

dir.create(
  "figures",
  showWarnings = FALSE,
  recursive = TRUE
)

# 11A. Visualize Comparative Convergence Trajectories ---------
#
# Fixed-iteration configurations were selected to
# isolate the effects of learning rate selection.
#
# Relative MSE differences from the OLS minimum were
# visualized using logarithmic scaling to facilitate
# comparisons across substantially different
# convergence rates.
#
# The established convergence threshold was included
# as a reference line.
#
# Convergence markers identify the actual MSE gap
# observed at the first iteration satisfying the
# established convergence criterion.


convergence_plot_data <- optimization_history %>%
  filter(
    Configuration %in% c(
      "Original Baseline",
      "Experimental Baseline",
      "Theoretical Baseline"
    ),
    Iteration <= 2000,
    is.finite(OLS_Gap_Pct),
    OLS_Gap_Pct > 0
  ) %>%
  mutate(
    Configuration = factor(
      Configuration,
      levels = configuration_order
    )
  )


# Identify actual convergence observations.

convergence_markers <- optimization_plot_data %>%
  filter(
    Configuration %in% c(
      "Original Baseline",
      "Experimental Baseline",
      "Theoretical Baseline"
    )
  ) %>%
  select(
    Configuration,
    Iterations_to_Tolerance
  ) %>%
  inner_join(
    convergence_plot_data,
    by = c(
      "Configuration",
      "Iterations_to_Tolerance" = "Iteration"
    )
  ) %>%
  rename(
    Iteration = Iterations_to_Tolerance
  )


p_optimization_convergence <- ggplot(
  convergence_plot_data,
  aes(
    x = Iteration,
    y = OLS_Gap_Pct,
    color = Configuration
  )
) +
  
  geom_line(
    linewidth = 1
  ) +
  
  geom_hline(
    yintercept = convergence_tolerance * 100,
    linetype = "dashed",
    color = "#475569",
    linewidth = 0.8
  ) +
  
  geom_point(
    data = convergence_markers,
    size = 3
  ) +
  
  geom_text(
    data = convergence_markers,
    aes(
      label = comma(Iteration)
    ),
    vjust = -1.2,
    size = 3.5,
    show.legend = FALSE
  ) +
  
  scale_x_continuous(
    trans = "log1p",
    breaks = c(
      0, 10, 27, 100, 500, 1000, 2000
    ),
    labels = label_comma(),
    expand = expansion(
      mult = c(0.03, 0.08)
    )
  ) +
  
  scale_y_log10(
    labels = label_scientific()
  ) +
  
  scale_color_manual(
    values = optimization_colors
  ) +
  
  labs(
    title = "Comparative Convergence Trajectories",
    
    subtitle = paste0(
      "Theoretically derived learning rates accelerate\n",
      "convergence toward the OLS minimum"
    ),
    
    x = "Iteration (Log-Transformed Scale)",
    
    y = "MSE Difference from OLS (%)",
    
    caption = paste0(
      "Dashed line represents the 0.1% MSE tolerance.\n",
      "Markers identify the first iteration satisfying ",
      "the convergence criterion.\n",
      "Only positive OLS gaps are displayed; ",
      "trajectories are restricted to the first 2,000 iterations."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 9)
  )


print(p_optimization_convergence)

# 11B. Visualize Executed Iteration Requirements --------------
#
# Total executed iterations were compared across
# experimental configurations to demonstrate the
# computational work avoided through early stopping.


iteration_plot_data <- optimization_plot_data %>%
  mutate(
    Plot_Label = paste0(
      comma(Iterations_Completed),
      " iterations"
    )
  )


p_optimization_iterations <- ggplot(
  iteration_plot_data,
  aes(
    x = Iterations_Completed,
    y = Configuration,
    fill = Configuration
  )
) +
  
  geom_col(
    width = 0.65
  ) +
  
  geom_text(
    aes(label = Plot_Label),
    hjust = -0.1,
    size = 3.8,
    color = "#17324F"
  ) +
  
  scale_fill_manual(
    values = optimization_colors
  ) +
  
  scale_y_discrete(
    limits = rev(configuration_order)
  ) +
  
  scale_x_continuous(
    labels = label_comma(),
    expand = expansion(
      mult = c(0, 0.28)
    )
  ) +
  
  labs(
    title = "Executed Iteration Requirements",
    
    subtitle = paste(
      "Early stopping eliminates coefficient updates",
      "after convergence tolerance is satisfied"
    ),
    
    x = "Total Executed Iterations",
    
    y = NULL,
    
    caption = paste(
      "All configurations were allocated a maximum",
      "of 5,000 iterations."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "none",
    panel.grid.major.y = element_blank()
  )


print(p_optimization_iterations)

# 11C. Visualize Computational Runtime Distributions ---------
#
# Runtime distributions were visualized using boxplots
# to assess central tendency, dispersion, and unusually
# long computational executions.
#
# Logarithmic scaling was employed due to substantial
# runtime differences between fixed-iteration and
# early stopping configurations.
#
# Individual runtime observations were retained to
# provide transparency regarding measurement variability.
#
# A fixed random seed was applied to the jittered
# observations to ensure reproducible visual positioning.


p_optimization_runtime <- ggplot(
  runtime_plot_data,
  aes(
    x = Runtime_Milliseconds,
    y = Configuration,
    fill = Configuration
  )
) +
  
  geom_boxplot(
    width = 0.5,
    alpha = 0.65,
    outlier.shape = NA
  ) +
  
  geom_jitter(
    aes(color = Configuration),
    alpha = 0.45,
    size = 1.5,
    position = position_jitter(
      width = 0,
      height = 0.12,
      seed = benchmark_seed
    )
  ) +
  
  scale_x_log10(
    breaks = c(
      1, 2, 5, 10, 25, 50,
      100, 250, 500, 1000
    ),
    labels = label_comma()
  ) +
  
  scale_y_discrete(
    limits = rev(configuration_order)
  ) +
  
  scale_fill_manual(
    values = optimization_colors
  ) +
  
  scale_color_manual(
    values = optimization_colors
  ) +
  
  labs(
    title = "Computational Runtime Distributions",
    
    subtitle = paste(
      "Repeated benchmarking demonstrates substantial",
      "\nruntime improvements through early stopping"
    ),
    
    x = "Runtime in Milliseconds (Log Scale)",
    
    y = NULL,
    
    caption = paste(
      "30 measured executions per configuration;",
      "150 total observations.",
      "\nIndividual points represent measured runtimes.",
      "\nBoxplot statistics were calculated on the log-transformed scale."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "none",
    panel.grid.major.y = element_blank()
  )


print(p_optimization_runtime)

# 11D. Visualize Relative Computational Speedup ---------------
#
# Computational speedup was calculated relative to
# the median runtime of the original baseline.
#
# A reference value of one represents equivalent
# computational runtime.
#
# Values greater than one indicate faster execution,
# whereas values below one indicate slower execution
# relative to the original baseline.
#
# Logarithmic scaling was employed to accommodate
# substantial differences in computational speedup
# across experimental configurations.


speedup_plot_data <- optimization_plot_data %>%
  mutate(
    Plot_Label = paste0(
      if_else(
        Speedup_Factor >= 10,
        number(Speedup_Factor, accuracy = 1),
        number(Speedup_Factor, accuracy = 0.01)
      ),
      "\u00D7"
    )
  )


p_optimization_speedup <- ggplot(
  speedup_plot_data,
  aes(
    x = Speedup_Factor,
    y = Configuration,
    color = Configuration
  )
) +
  
  geom_vline(
    xintercept = 1,
    linetype = "dashed",
    color = "#475569",
    linewidth = 0.8
  ) +
  
  geom_point(
    size = 5
  ) +
  
  geom_text(
    aes(label = Plot_Label),
    hjust = -0.25,
    size = 3.8,
    show.legend = FALSE
  ) +
  
  scale_x_log10(
    breaks = c(
      0.5, 1, 2, 5, 10,
      25, 50, 100, 200
    ),
    
    labels = label_number(
      suffix = "\u00D7"
    ),
    
    expand = expansion(
      mult = c(0.08, 0.20)
    )
  ) +
  
  scale_y_discrete(
    limits = rev(configuration_order)
  ) +
  
  scale_color_manual(
    values = optimization_colors
  ) +
  
  labs(
    title = "Relative Computational Speedup",
    
    subtitle = paste0(
      "Theoretical optimization achieves the greatest\n",
      "observed improvement in median runtime"
    ),
    
    x = "Speedup Relative to Original Baseline (Log Scale)",
    
    y = NULL,
    
    caption = paste0(
      "Speedup = original baseline median runtime / ",
      "configuration median runtime.\n",
      "Dashed line represents equivalent runtime (1\u00D7).\n",
      "Median runtimes were calculated from 30 ",
      "measured executions per configuration."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "none",
    panel.grid.major.y = element_blank()
  )


print(p_optimization_speedup)

# 11E. Visualize Numerical Solution Quality -------------------
#
# Numerical solution quality was assessed according
# to the percentage difference between the final
# gradient descent MSE and the OLS minimum MSE.
#
# The predetermined convergence threshold was
# included as a reference line to assess whether
# computational improvements were achieved while
# maintaining acceptable numerical solution quality.
#
# Unlike computational runtime and convergence
# trajectories, a linear scale was retained to
# facilitate direct comparison against the established
# convergence tolerance.


quality_plot_data <- optimization_plot_data %>%
  mutate(
    Plot_Label = if_else(
      abs(OLS_Gap_Pct) < 0.0001,
      
      "<0.0001%",
      
      paste0(
        number(
          OLS_Gap_Pct,
          accuracy = 0.0001
        ),
        "%"
      )
    )
  )


p_optimization_quality <- ggplot(
  quality_plot_data,
  aes(
    x = OLS_Gap_Pct,
    y = Configuration,
    color = Configuration
  )
) +
  
  geom_vline(
    xintercept = convergence_tolerance * 100,
    linetype = "dashed",
    color = "#B58A43",
    linewidth = 1
  ) +
  
  geom_point(
    size = 5
  ) +
  
  geom_text(
    aes(
      label = Plot_Label,
      hjust = if_else(
        Early_Stopping,
        1.25,
        -0.25
      )
    ),
    size = 3.8,
    color = "#17324F",
    show.legend = FALSE
  ) +
  
  scale_x_continuous(
    labels = label_number(
      accuracy = 0.01,
      suffix = "%"
    ),
    
    breaks = seq(
      0,
      convergence_tolerance * 100,
      by = 0.02
    ),
    
    expand = expansion(
      mult = c(0.05, 0.25)
    )
  ) +
  
  scale_y_discrete(
    limits = rev(configuration_order)
  ) +
  
  scale_color_manual(
    values = optimization_colors
  ) +
  
  labs(
    title = "Numerical Solution Quality",
    
    subtitle = paste0(
      "All configurations satisfy the established\n",
      "OLS convergence tolerance"
    ),
    
    x = "Final MSE Difference from OLS (%)",
    
    y = NULL,
    
    caption = paste0(
      "Gold dashed line represents the maximum ",
      "acceptable MSE difference of 0.1%.\n",
      "Values below 0.0001% are displayed using ",
      "a common reporting threshold.\n",
      "Numerical solution quality was evaluated ",
      "using training data."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "none",
    panel.grid.major.y = element_blank()
  )


print(p_optimization_quality)

# 11F. Visualize Optimization Efficiency Trade-Off ------------
#
# Computational runtime and numerical solution
# quality were evaluated jointly to assess the
# trade-off associated with early termination.
#
# The preferred configuration was identified as the
# configuration exhibiting the lowest median runtime
# while satisfying the established MSE tolerance.
#
# Logarithmic scaling was applied to computational
# runtime, whereas a linear scale was retained for
# numerical solution quality.
#
# The acceptable convergence region was visually
# distinguished to facilitate interpretation of the
# optimization trade-off.


p_optimization_tradeoff <- ggplot(
  optimization_plot_data,
  aes(
    x = Median_Runtime_MS,
    y = OLS_Gap_Pct,
    color = Configuration
  )
) +
  
  annotate(
    "rect",
    xmin = min(
      optimization_plot_data$Median_Runtime_MS
    ) / 1.5,
    
    xmax = max(
      optimization_plot_data$Median_Runtime_MS
    ) * 1.5,
    
    ymin = 0,
    
    ymax = convergence_tolerance * 100,
    
    fill = "#217D87",
    
    alpha = 0.12
  ) +
  
  geom_hline(
    yintercept = convergence_tolerance * 100,
    linetype = "dashed",
    color = "#B58A43",
    linewidth = 0.9
  ) +
  
  geom_point(
    size = 5
  ) +
  
  geom_point(
    data = preferred_configuration,
    aes(
      x = Median_Runtime_MS,
      y = OLS_Gap_Pct
    ),
    inherit.aes = FALSE,
    shape = 21,
    fill = NA,
    color = "#17324F",
    size = 9,
    stroke = 1
  ) +
  
  scale_x_log10(
    breaks = c(
      1, 2, 5, 10, 25,
      50, 100, 250, 500
    ),
    labels = label_comma(),
    expand = expansion(
      mult = c(0.08, 0.08)
    )
  ) +
  
  scale_y_continuous(
    labels = label_number(
      accuracy = 0.01,
      suffix = "%"
    ),
    
    breaks = seq(
      0,
      convergence_tolerance * 100,
      by = 0.02
    )
  ) +
  
  coord_cartesian(
    ylim = c(
      -0.005,
      convergence_tolerance * 100 * 1.1
    )
  ) +
  
  scale_color_manual(
    values = optimization_colors
  ) +
  
  labs(
    title = "Computational Efficiency and Numerical Accuracy",
    
    subtitle = paste0(
      "The preferred configuration minimizes median runtime\n",
      "while satisfying the established convergence tolerance"
    ),
    
    x = "Median Runtime in Milliseconds (Log Scale)",
    
    y = "Final MSE Difference from OLS (%)",
    
    caption = paste0(
      "Shaded region represents the acceptable MSE tolerance.\n",
      "Outlined point identifies the preferred configuration.\n",
      "Fixed-iteration configurations have nearly identical ",
      "MSE gaps and may overlap.\n",
      "Numerical solution quality was evaluated using training data."
    )
  ) +
  
  optimization_theme +
  
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 9)
  ) +
  
  guides(
    color = guide_legend(
      nrow = 2,
      byrow = TRUE
    )
  )


print(p_optimization_tradeoff)

# 11G. Export Optimization Visualizations --------------------
#
# All analytical visualizations were exported as
# high-resolution PNG files to support subsequent
# research reporting and GitHub publication.

optimization_figures <- list(
  "optimization_convergence.png" =
    p_optimization_convergence,
  
  "optimization_executed_iterations.png" =
    p_optimization_iterations,
  
  "optimization_runtime_distributions.png" =
    p_optimization_runtime,
  
  "optimization_computational_speedup.png" =
    p_optimization_speedup,
  
  "optimization_numerical_quality.png" =
    p_optimization_quality,
  
  "optimization_efficiency_tradeoff.png" =
    p_optimization_tradeoff
)

for (figure_name in names(optimization_figures)) {
  
  ggsave(
    filename = file.path(
      "figures",
      figure_name
    ),
    plot = optimization_figures[[figure_name]],
    width = 11,
    height = 6.5,
    units = "in",
    dpi = 300,
    bg = "white"
  )
}

figure_verification <- tibble(File = file.path("figures", names(optimization_figures))) %>% mutate(Exists = file.exists(File), File_Size_KB = file.info(File)$size / 1024, Export_Valid = Exists & is.finite(File_Size_KB) & File_Size_KB > 0)
stopifnot(nrow(figure_verification) == 6, all(figure_verification$Export_Valid))
print(figure_verification, n = Inf)

# 12. Export Experimental Results ----------------------------
#
# Experimental results were exported to structured
# CSV files to facilitate reproducibility, independent
# verification, subsequent analytical comparisons,
# and research documentation.
#
# Full numerical precision was retained throughout
# the exported results. Rounding was reserved for
# visualization and research reporting.


# 12A. Establish Results Directory ---------------------------

dir.create(
  "results",
  showWarnings = FALSE,
  recursive = TRUE
)

# 12B. Establish Experimental Export Objects -----------------
#
# Experimental results were organized according to
# their analytical purpose, including optimization
# parameters, algorithm validation, convergence
# performance, computational benchmarking, and
# comparative efficiency assessments.


optimization_exports <- list(
  
  # Experimental Parameters
  
  "optimization_parameters.csv" =
    optimization_parameters,
  
  "optimization_configurations.csv" =
    optimization_configurations,
  
  # Algorithm Validation
  
  "optimization_baseline_verification.csv" =
    baseline_verification,
  
  "optimization_coefficient_verification.csv" =
    coefficient_verification,
  
  "optimization_algorithm_validation.csv" =
    validation_summary,
  
  "optimization_early_stopping_validation.csv" =
    early_stopping_validation,
  
  "optimization_experiment_validation.csv" =
    optimization_validation,
  
  "optimization_history_verification.csv" =
    history_verification,
  
  # Experimental Results
  
  "optimization_preliminary_results.csv" =
    preliminary_results,
  
  "optimization_relative_efficiency.csv" =
    relative_efficiency,
  
  "optimization_summary.csv" =
    optimization_summary,
  
  "optimization_convergence_history.csv" =
    optimization_history,
  
  # Computational Benchmarking
  
  "optimization_benchmark_parameters.csv" =
    benchmark_parameters,
  
  "optimization_benchmark_environment.csv" =
    benchmark_environment,
  
  "optimization_runtime_observations.csv" =
    runtime_results,
  
  "optimization_runtime_summary.csv" =
    runtime_summary,
  
  "optimization_runtime_validation.csv" =
    runtime_validation,
  
  "optimization_runtime_efficiency.csv" =
    runtime_efficiency,
  
  # Comprehensive Efficiency Assessment
  
  "optimization_comprehensive_efficiency.csv" =
    comprehensive_efficiency,
  
  "optimization_scorecard.csv" =
    optimization_scorecard,
  
  "optimization_early_stopping_contribution.csv" =
    early_stopping_contribution,
  
  "optimization_learning_rate_contribution.csv" =
    learning_rate_contribution,
  
  "optimization_preferred_configuration.csv" =
    preferred_configuration_summary,
  
  "optimization_efficiency_validation.csv" =
    efficiency_validation
)


# Verify the number of experimental export objects.

length(optimization_exports)

# 12C. Validate Experimental Export Objects ------------------
#
# Export objects were evaluated prior to file
# generation to ensure that each contained a valid,
# non-empty tabular representation of the
# experimental findings.


export_object_validation <- tibble(
  
  File = names(optimization_exports),
  
  Is_Data_Frame = vapply(
    optimization_exports,
    is.data.frame,
    logical(1)
  ),
  
  Rows = vapply(
    optimization_exports,
    nrow,
    integer(1)
  ),
  
  Columns = vapply(
    optimization_exports,
    ncol,
    integer(1)
  )
  
) %>%
  
  mutate(
    
    Export_Ready =
      Is_Data_Frame &
      Rows > 0 &
      Columns > 0
    
  )


print(
  export_object_validation,
  n = Inf,
  width = Inf
)


stopifnot(
  nrow(export_object_validation) == 24,
  all(export_object_validation$Export_Ready)
)


cat(
  "\nAll experimental export objects passed validation.\n"
)

# 12D. Export Experimental Results ---------------------------
#
# Validated experimental objects were exported as
# structured CSV files to preserve analytical results
# and supporting methodological evidence.
#
# Numerical values were retained without explicit
# rounding to facilitate subsequent analysis and
# independent verification.


for (export_name in names(optimization_exports)) {
  
  readr::write_csv(
    optimization_exports[[export_name]],
    file.path(
      "results",
      export_name
    )
  )
}


cat(
  "\nAll experimental results successfully exported.\n"
)

# 12E. Verify Experimental File Exports ----------------------
#
# Exported CSV files were independently re-imported
# to verify successful file generation and structural
# consistency with the original analytical objects.
#
# Validation criteria included file existence,
# positive file size, matching observation counts,
# matching variable counts, and consistent
# column names.


export_file_verification <- bind_rows(
  
  lapply(
    
    names(optimization_exports),
    
    function(export_name) {
      
      file_path <- file.path(
        "results",
        export_name
      )
      
      original_data <-
        optimization_exports[[export_name]]
      
      imported_data <- readr::read_csv(
        file_path,
        show_col_types = FALSE
      )
      
      tibble(
        
        File = export_name,
        
        Exists = file.exists(file_path),
        
        File_Size_KB =
          file.info(file_path)$size / 1024,
        
        Expected_Rows = nrow(original_data),
        
        Exported_Rows = nrow(imported_data),
        
        Expected_Columns = ncol(original_data),
        
        Exported_Columns = ncol(imported_data),
        
        Row_Count_Valid =
          nrow(original_data) ==
          nrow(imported_data),
        
        Column_Count_Valid =
          ncol(original_data) ==
          ncol(imported_data),
        
        Column_Names_Valid = identical(
          names(original_data),
          names(imported_data)
        )
        
      )
      
    }
    
  )
  
) %>%
  
  mutate(
    
    Export_Valid =
      Exists &
      is.finite(File_Size_KB) &
      File_Size_KB > 0 &
      Row_Count_Valid &
      Column_Count_Valid &
      Column_Names_Valid
    
  )


print(
  export_file_verification,
  n = Inf,
  width = Inf
)


stopifnot(
  nrow(export_file_verification) == 24,
  all(export_file_verification$Export_Valid)
)


cat(
  "\nAll experimental CSV files passed export validation.\n"
)

# 12F. Summarize Experimental Exports -------------------------
#
# A consolidated export summary was generated to
# document the volume of experimental results
# preserved and the overall success of the
# file validation procedure.


export_summary <- tibble(
  
  Total_Files =
    nrow(export_file_verification),
  
  Successful_Exports =
    sum(export_file_verification$Export_Valid),
  
  Failed_Exports =
    sum(!export_file_verification$Export_Valid),
  
  Total_Exported_Rows =
    sum(export_file_verification$Exported_Rows),
  
  Total_File_Size_KB =
    sum(export_file_verification$File_Size_KB),
  
  Export_Success_Pct =
    mean(export_file_verification$Export_Valid) * 100
  
)


print(
  export_summary,
  width = Inf
)


stopifnot(
  export_summary$Failed_Exports == 0,
  export_summary$Export_Success_Pct == 100
)

# 13. Analysis and Discussion --------------------------------
#
# The present experiment investigated whether
# theoretically informed learning rate selection
# and tolerance-based early stopping could improve
# the computational efficiency of batch gradient
# descent while maintaining acceptable numerical
# solution quality.
#
# Experimental findings were interpreted relative
# to the original gradient descent implementation,
# empirically selected learning rates, and the
# analytical OLS minimum.
#
# All interpretations were restricted to the
# training-phase optimization experiment.


# 13A. Algorithm Validation ---------------------------------
#
# Prior to evaluating optimization performance,
# the enhanced gradient descent implementation
# was assessed against the original implementation
# to establish numerical and computational
# consistency.
#
# Both implementations were evaluated using an
# identical learning rate of 0.01 and a fixed
# allocation of 5,000 iterations.
#
# Results demonstrated identical final MSE values
# and coefficient estimates across all 14 model
# parameters.
#
# The maximum absolute coefficient difference
# and final MSE difference were both equal to zero
# at the recorded numerical precision.
#
# Furthermore, all six algorithm validation
# criteria were satisfied, including coefficient
# equivalence, MSE equivalence, iteration accounting,
# convergence history integrity, final MSE
# consistency, and expected stopping behavior.
#
# These findings establish numerical equivalence
# between the original and enhanced implementations
# under the evaluated baseline conditions.
#
# Consequently, subsequent differences in
# optimization performance can be interpreted
# in relation to learning rate selection and
# early stopping rather than unintended changes
# to the underlying coefficient update procedure.

# 13B. Learning Rate Optimization ---------------------------
#
# Learning rate selection demonstrated a substantial
# influence on the convergence efficiency of batch
# gradient descent.
#
# The original learning rate of 0.01 required
# 1,909 iterations to satisfy the predetermined
# convergence tolerance of 0.1% above the OLS
# minimum MSE.
#
# In comparison, the empirically selected learning
# rate of 0.50 required only 37 iterations,
# representing a 98.06% reduction in iterations
# required to satisfy the convergence criterion.
#
# The theoretically derived learning rate of
# approximately 0.680 further reduced the
# convergence requirement to 27 iterations,
# representing a 98.59% reduction relative to
# the original learning rate.
#
# Relative to the empirically selected learning
# rate, theoretical optimization reduced the
# convergence requirement by an additional
# 10 iterations, or approximately 27.03%.
#
# These findings demonstrate the practical value
# of incorporating the mathematical properties
# of the objective function into learning rate
# selection.
#
# Specifically, the theoretically derived learning
# rate minimizes the worst-case contraction factor
# associated with the quadratic least-squares
# objective under the evaluated conditions.
#
# Although this theoretical property does not
# guarantee the fastest empirical convergence
# for every initialization or dataset, the
# observed results demonstrate its effectiveness
# within the present experimental setting.

# 13C. Early Stopping Effectiveness -------------------------
#
# Tolerance-based early stopping demonstrated
# substantial improvements in computational
# efficiency by eliminating unnecessary coefficient
# updates following satisfaction of the established
# convergence criterion.
#
# Under the empirically selected learning rate
# of 0.50, early stopping reduced the total
# number of executed iterations from 5,000
# to 37.
#
# This represents a reduction of 4,963 iterations,
# or approximately 99.26%.
#
# Under the theoretically derived learning rate
# of approximately 0.680, early stopping reduced
# the total number of executed iterations from
# 5,000 to 27.
#
# This represents a reduction of 4,973 iterations,
# or approximately 99.46%.
#
# Despite these substantial reductions in
# computational work, both optimized configurations
# maintained final MSE values within the established
# convergence tolerance of 0.1% above the OLS minimum.
#
# The empirically optimized configuration produced
# a final MSE difference of approximately 0.0865%,
# whereas the theoretically optimized configuration
# produced a difference of approximately 0.0797%.
#
# Relative to the OLS minimum RMSE, these differences
# corresponded to increases of approximately $6.13
# and $5.65, respectively.
#
# These findings demonstrate that substantial
# reductions in computational work were achieved
# while maintaining the predetermined standard
# of numerical solution quality.
#
# Furthermore, both optimized configurations
# terminated at the first iteration satisfying
# the established convergence criterion.
#
# This behavior was independently verified through
# examination of the MSE values immediately
# preceding and following convergence.
#
# Collectively, these findings demonstrate the
# effectiveness of tolerance-based early stopping
# as a computational optimization strategy within
# the present least-squares regression experiment.

# 13D. Computational Runtime Efficiency --------------------
#
# Computational runtime benchmarking was conducted
# to determine whether improvements in convergence
# efficiency and reductions in executed iterations
# translated into measurable improvements in
# computational performance.
#
# Each of the five experimental configurations
# was evaluated across 30 measured executions,
# resulting in 150 runtime observations.
#
# Execution order was randomized to mitigate
# potential systematic ordering effects during
# computational benchmarking.
#
# Median runtime was selected as the primary
# measure of computational performance due to
# its relative resistance to unusually long
# execution times.
#
# The original baseline configuration produced
# a median runtime of approximately 323 milliseconds.
#
# In comparison, the empirically optimized
# configuration produced a median runtime of
# approximately 2.38 milliseconds, representing
# an observed computational speedup of
# approximately 135 times.
#
# The theoretically optimized configuration
# produced a median runtime of approximately
# 1.79 milliseconds, representing an observed
# computational speedup of approximately
# 180 times relative to the original baseline.
#
# These improvements corresponded to median
# runtime reductions of approximately 99.3%
# and 99.4%, respectively.
#
# Comparisons between configurations employing
# identical learning rates further demonstrated
# the contribution of early stopping to
# computational efficiency.
#
# The introduction of early stopping produced
# computational speedups of approximately
# 141 times under the empirically selected
# learning rate and 182 times under the
# theoretically derived learning rate.
#
# Conversely, fixed-iteration configurations
# exhibited comparable median runtimes despite
# substantial differences in convergence rates.
#
# This finding demonstrates that accelerated
# numerical convergence does not necessarily
# produce computational runtime improvements
# when the algorithm continues executing a
# predetermined number of iterations.
#
# Consequently, early stopping served as the
# primary mechanism through which improvements
# in convergence efficiency were translated
# into measurable computational savings.
#
# Runtime variability remained evident across
# all experimental configurations, with the
# optimized configurations exhibiting greater
# relative variability due to their substantially
# shorter execution durations.
#
# Accordingly, computational speedup estimates
# should be interpreted as descriptive,
# environment-specific measurements rather
# than universally generalizable performance
# guarantees.
#
# Additionally, measured runtimes excluded the
# computational cost associated with establishing
# the OLS benchmark and theoretical learning
# rate prior to optimization.
#
# Therefore, the observed computational speedups
# represent improvements in gradient descent
# execution rather than end-to-end improvements
# in the complete analytical workflow.

# 13E. Research Hypothesis Evaluation -----------------------
#
# Four research hypotheses were established prior
# to conducting the optimization refinement
# experiment.
#
# Each hypothesis was evaluated through controlled
# experimental comparisons of convergence efficiency,
# executed iterations, numerical solution quality,
# and computational runtime.
#
# Hypothesis evaluations were based on descriptive
# experimental evidence rather than inferential
# statistical significance testing.


# H1. Theoretical Learning Rate Optimization ----------------
#
# It was hypothesized that the theoretically derived
# learning rate would demonstrate comparable or
# greater convergence efficiency relative to the
# empirically selected learning rate.
#
# The theoretically derived learning rate required
# 27 iterations to satisfy the convergence criterion,
# compared with 37 iterations under the empirically
# selected learning rate.
#
# This represents a 27.03% reduction in convergence
# requirements relative to empirical optimization.
#
# Conclusion: H1 was supported.


# H2. Early Stopping and Iteration Reduction -----------------
#
# It was hypothesized that tolerance-based early
# stopping would substantially reduce the total
# number of executed gradient descent iterations.
#
# Early stopping reduced executed iterations by
# 99.26% under the empirically selected learning
# rate and 99.46% under the theoretically derived
# learning rate.
#
# These findings demonstrate substantial reductions
# in computational work relative to the fixed
# allocation of 5,000 iterations.
#
# Conclusion: H2 was supported.


# H3. Preservation of Numerical Solution Quality ------------
#
# It was hypothesized that tolerance-based early
# stopping would maintain final MSE values within
# the established convergence tolerance of 0.1%
# above the OLS minimum.
#
# The empirically optimized configuration produced
# a final MSE gap of approximately 0.0865%, whereas
# the theoretically optimized configuration
# produced a final MSE gap of approximately 0.0797%.
#
# Both configurations satisfied the predetermined
# numerical convergence criterion.
#
# Conclusion: H3 was supported.


# H4. Computational Runtime Improvement ---------------------
#
# It was hypothesized that tolerance-based early
# stopping would reduce computational runtime
# relative to fixed-iteration configurations.
#
# Matched learning rate comparisons demonstrated
# computational speedups of approximately 141 times
# under empirical optimization and 182 times under
# theoretical optimization.
#
# Relative to the original baseline configuration,
# the theoretically optimized configuration
# achieved an observed computational speedup of
# approximately 180 times.
#
# Conclusion: H4 was supported.


# Overall Hypothesis Evaluation -----------------------------
#
# All four research hypotheses were supported
# by the observed experimental results.
#
# Collectively, these findings demonstrate that
# theoretically informed learning rate selection
# and tolerance-based early stopping improved
# computational efficiency while maintaining
# acceptable numerical solution quality within
# the evaluated experimental conditions.
#
# These conclusions remain conditional upon the
# dataset, model specification, convergence
# criterion, and computational environment
# employed throughout the experiment.

# 13F. Preferred Configuration Justification ----------------
#
# Selection of the preferred optimization
# configuration was based on the joint evaluation
# of computational efficiency and numerical
# solution quality.
#
# Specifically, the preferred configuration was
# defined as the configuration exhibiting the
# lowest observed median computational runtime
# while satisfying the predetermined convergence
# tolerance.
#
# Under this selection criterion, the theoretically
# optimized configuration was identified as the
# preferred gradient descent implementation.
#
# This configuration employed a theoretically
# derived learning rate of approximately 0.680
# in conjunction with tolerance-based early
# stopping.
#
# The configuration satisfied the established
# convergence criterion after only 27 iterations,
# representing a 98.59% reduction in convergence
# requirements relative to the original learning
# rate of 0.01.
#
# Furthermore, early stopping eliminated 4,973
# of the originally allocated 5,000 iterations,
# representing a 99.46% reduction in executed
# coefficient updates.
#
# Computational benchmarking demonstrated a
# median runtime of approximately 1.79 milliseconds,
# corresponding to an observed computational
# speedup of approximately 180 times relative
# to the original baseline configuration.
#
# Despite these substantial improvements in
# computational efficiency, the final MSE remained
# approximately 0.0797% above the OLS minimum,
# satisfying the established convergence tolerance
# of 0.1%.
#
# The corresponding training RMSE was approximately
# $5.65 greater than the OLS minimum RMSE,
# representing a relative increase of approximately
# 0.0398%.
#
# Consequently, the theoretically optimized
# configuration demonstrated the most favorable
# observed balance between computational runtime
# and numerical solution quality under the
# established selection criterion.
#
# However, satisfaction of the training-phase
# convergence criterion does not independently
# establish coefficient equivalence, predictive
# equivalence, or out-of-sample generalizability.
#
# Accordingly, the theoretically optimized
# configuration will be retained for subsequent
# OLS coefficient benchmarking, predictive
# performance evaluation, and residual analysis.
#
# The final assessment of model suitability will
# remain dependent upon the results of these
# subsequent analytical procedures.

# 14. Methodological Limitations -----------------------------
#
# Although the optimization refinement experiment
# demonstrated substantial improvements in
# computational efficiency, several methodological
# limitations should be considered when interpreting
# the experimental findings.


# 14A. Dataset and Generalizability --------------------------
#
# The present experiment was conducted using a
# synthetic human resources dataset consisting
# of 1,000 employee observations.
#
# Although synthetic data provides a controlled
# environment for evaluating statistical learning
# methodologies, it may not fully represent the
# complexity, variability, and underlying
# relationships observed within actual
# organizational compensation data.
#
# Furthermore, optimization performance was
# evaluated using a single training partition
# consisting of 800 employee observations.
#
# Consequently, the observed convergence behavior
# and computational improvements may not directly
# generalize to larger datasets, alternative
# model specifications, or different feature
# distributions.
#
# Additional experimentation across multiple
# datasets, sample sizes, and feature dimensions
# would strengthen the external validity of
# the observed findings.

# 14B. Dependence on the OLS Benchmark ----------------------
#
# The tolerance-based early stopping procedure
# employed throughout the experiment was dependent
# upon prior knowledge of the analytical OLS
# minimum MSE.
#
# Although this approach provided a controlled
# benchmark for evaluating numerical convergence,
# it assumes that the minimum objective function
# value can be established prior to optimization.
#
# In practical applications involving more complex
# objective functions, an analytical solution may
# be unavailable or computationally impractical.
#
# Consequently, the implemented early stopping
# procedure should be interpreted as a benchmark-
# dependent experimental optimization strategy
# rather than a universally applicable stopping
# criterion.
#
# Alternative stopping criteria, including
# gradient magnitude, relative changes in the
# objective function, and validation-based
# performance monitoring, warrant consideration
# in subsequent research.
#
# Additionally, the implemented early stopping
# procedure was designed to improve computational
# efficiency rather than serve as a statistical
# regularization technique.

# 14C. Theoretical Learning Rate Assumptions -----------------
#
# The theoretically derived learning rate was
# established using the spectral properties of
# the Hessian matrix associated with the
# least-squares objective function.
#
# This approach is particularly appropriate for
# quadratic objective functions exhibiting
# positive-definite Hessian matrices.
#
# However, the theoretical learning rate minimizes
# the worst-case contraction factor and does not
# necessarily guarantee the fastest observed
# convergence for every coefficient initialization
# or convergence criterion.
#
# Furthermore, the computational cost associated
# with determining Hessian eigenvalues may become
# increasingly consequential as feature
# dimensionality increases.
#
# Accordingly, the theoretical optimization
# strategy evaluated within the present experiment
# may not provide equivalent computational
# advantages when applied to substantially
# larger or non-quadratic optimization problems.

# 14D. Computational Benchmarking Limitations ----------------
#
# Computational runtime measurements were obtained
# within a single hardware and software environment.
#
# Although repeated benchmarking and randomized
# execution ordering were employed to improve
# measurement reliability, runtime observations
# remained susceptible to operating system activity,
# memory allocation, garbage collection, and
# other computational processes.
#
# Furthermore, the relatively short execution
# durations associated with the optimized
# configurations contributed to greater relative
# runtime variability.
#
# The computational costs associated with data
# preprocessing, feature engineering, analytical
# OLS estimation, and theoretical learning rate
# determination were excluded from the measured
# gradient descent execution times.
#
# Consequently, the observed computational
# speedups represent improvements in algorithm
# execution rather than improvements across
# the complete analytical workflow.
#
# Runtime findings should therefore be interpreted
# as descriptive, environment-specific measurements
# rather than universally generalizable estimates
# of computational performance.

# 14E. Convergence Tolerance and Numerical Precision ---------
#
# Numerical convergence was evaluated using a
# predetermined tolerance of 0.1% above the
# analytical OLS minimum MSE.
#
# Although this threshold provided a consistent
# criterion for comparing experimental
# configurations, alternative tolerance values
# may produce different convergence requirements,
# computational runtimes, and preferred
# optimization configurations.
#
# Furthermore, satisfaction of an objective
# function tolerance does not independently
# establish equivalence between individual
# coefficient estimates.
#
# Minor numerical fluctuations were also observed
# as gradient descent approached the analytical
# OLS minimum, consistent with the limitations
# of floating-point arithmetic.
#
# Consequently, numerical equivalence should be
# evaluated using appropriate computational
# tolerances rather than requiring exact
# mathematical equality.
#
# Additional sensitivity analyses across multiple
# convergence thresholds would provide a more
# comprehensive assessment of the relationship
# between computational efficiency and numerical
# solution quality.

# 14F. Predictive Performance and Statistical Inference ------
#
# The present experiment focused exclusively
# on training-phase optimization performance.
#
# The held-out testing partition was not utilized
# during learning rate selection, early stopping
# evaluation, computational benchmarking, or
# preferred configuration identification.
#
# Consequently, the observed numerical convergence
# and computational improvements do not independently
# establish out-of-sample predictive accuracy,
# predictive equivalence, or model generalizability.
#
# Furthermore, research hypotheses were evaluated
# using descriptive experimental comparisons
# rather than formal inferential statistical
# significance testing.
#
# Accordingly, conclusions regarding optimization
# effectiveness remain conditional upon the
# evaluated experimental design.
#
# Subsequent analytical procedures will assess
# coefficient agreement with the analytical OLS
# solution, out-of-sample predictive performance,
# and residual behavior to establish a more
# comprehensive evaluation of model suitability.

# 14G. Concluding Remarks ------------------------------------
#
# Despite the identified methodological limitations,
# the present experiment demonstrated the practical
# value of integrating theoretically informed
# learning rate selection with tolerance-based
# early stopping.
#
# The theoretically optimized configuration
# achieved substantial reductions in convergence
# requirements, executed iterations, and measured
# computational runtime while maintaining the
# established standard of numerical solution
# quality.
#
# These findings provide a methodological foundation
# for subsequent coefficient benchmarking and
# predictive performance evaluation.
#
# The theoretically optimized gradient descent
# configuration will therefore be retained for
# the next phase of the analytical investigation.


# End of Script 08 -------------------------------------------
project_table(optimization_scorecard, "optimization_scorecard", "Optimization Performance", "Training objective and machine-specific runtime")
project_animation(optimization_history %>% filter(Configuration %in% c("Original Baseline", "Experimental Optimized", "Theoretical Optimized"), Iteration <= 250) %>% mutate(Series = Configuration), "optimization_early_stopping.gif", "Optimization and Early Stopping", "Optimized paths end at their actual stopping iteration")
