# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 06_gradient_descent.R
# Purpose: Implement batch gradient descent from scratch
# ============================================================

# 1. Load Engineered Features --------------------------------

source("scripts/05_feature_engineering.R")

# 2. Define Cost Function ------------------------------------

compute_cost <- function(X, y, beta) {
  
  predictions <- as.vector(X %*% beta)
  
  errors <- predictions - y
  
  cost <- mean(errors^2)
  
  return(cost)
}

# 3. Define Gradient Descent Function ------------------------

gradient_descent <- function(
    X,
    y,
    learning_rate = 0.01,
    iterations = 5000
) {
  
  n <- nrow(X)
  p <- ncol(X)
  
  # Initialize coefficients
  beta <- rep(0, p)
  
  # Store initial and subsequent cost values
  cost_history <- numeric(iterations + 1)
  
  cost_history[1] <- compute_cost(X, y, beta)
  
  # Iterative optimization
  for (i in seq_len(iterations)) {
    
    # Generate predictions
    predictions <- as.vector(X %*% beta)
    
    # Calculate prediction errors
    errors <- predictions - y
    
    # Calculate gradient
    gradient <- as.vector(
      (2 / n) * crossprod(X, errors)
    )
    
    # Update coefficients
    beta <- beta - learning_rate * gradient
    
    # Record cost
    cost_history[i + 1] <- compute_cost(X, y, beta)
    
    # Check for numerical divergence
    if (!is.finite(cost_history[i + 1])) {
      stop("Gradient descent diverged.")
    }
  }
  
  names(beta) <- colnames(X)
  
  return(list(
    coefficients = beta,
    cost_history = cost_history,
    learning_rate = learning_rate,
    iterations = iterations
  ))
}

# 4. Train Gradient Descent Model ----------------------------

gd_model <- gradient_descent(
  X = X_train_scaled,
  y = y_train,
  learning_rate = 0.01,
  iterations = 5000
)

# 5. Inspect Model Results -----------------------------------

round(gd_model$coefficients, 2)

initial_cost <- first(gd_model$cost_history)

final_cost <- last(gd_model$cost_history)

cost_reduction <- (
  (initial_cost - final_cost) / initial_cost
) * 100

cat("Initial MSE:", initial_cost, "\n")
cat("Final MSE:", final_cost, "\n")
cat("Cost Reduction (%):", cost_reduction, "\n")
cat("Training RMSE:", sqrt(final_cost), "\n")

# 6. Create Convergence Data ---------------------------------

convergence_data <- tibble(
  Iteration = 0:gd_model$iterations,
  Cost = gd_model$cost_history
)

# 7. Visualize Convergence -----------------------------------

convergence_plot <- ggplot(
  convergence_data,
  aes(x = Iteration, y = Cost)
) +
  geom_line(color = "#217D87", linewidth = 1) +
  scale_y_continuous(labels = scales::label_comma()) +
  labs(
    title = "Gradient Descent Convergence",
    subtitle = "Learning Rate: 0.01 | Iterations: 5,000",
    x = "Iteration",
    y = "Mean Squared Error"
  ) +
  theme_minimal()

print(convergence_plot)

# 8. Save Visualization --------------------------------------

ggsave(
  filename = "figures/gradient_descent_convergence.png",
  plot = convergence_plot,
  width = 10,
  height = 6,
  dpi = 300
)

# 9. Results and Interpretation -------------------------------
#
# Optimization Configuration:
#   Algorithm: Batch Gradient Descent
#   Learning Rate: 0.01
#   Iterations: 5,000
#   Training Observations: 800
#   Estimated Parameters: 14
#   Cost Function: Mean Squared Error (MSE)
#
# Observed Results:
#   Initial MSE: 10,900,008,418
#   Final MSE: 200,958,301
#   Cost Reduction: 98.16%
#   Training RMSE: $14,175.98
#
# Convergence Analysis:
# The cost function exhibited a substantial initial decline,
# followed by gradual improvement and apparent stabilization.
#
# Three approximate optimization phases were observed:
#
#   Iterations 0-200:
#     Rapid reduction in the cost function.
#
#   Iterations 200-1,000:
#     Gradual improvement in parameter estimates.
#
#   Iterations 1,000-5,000:
#     Apparent stabilization of the cost function.
#
# These findings suggest that a learning rate of 0.01 provides
# stable optimization for the standardized design matrix.
# However, visual stabilization alone does not establish
# convergence to the global minimum.


# 10. Coefficient Interpretation ------------------------------
#
# Intercept:
# The estimated intercept of $97,248.37 corresponds to the
# mean training salary because all predictor columns were
# centered during standardization.
#
# Tenure:
# A one-standard-deviation increase in employee tenure is
# associated with an estimated $23,653.64 increase in salary,
# holding all other predictors constant.
#
# Occupation:
# All occupational coefficients were negative under the
# reference coding of CIS Manager. This is consistent with
# the occupational salary differences observed during EDA.
#
# Work Arrangement:
# On-site and remote work arrangements exhibited relatively
# small standardized coefficients. Their incremental
# predictive contribution requires further investigation.
#
# Because categorical dummy variables were standardized,
# their coefficients must be transformed back to their
# original scale before interpreting category-level salary
# differences in dollars.


# 11. Methodological Limitations ------------------------------
#
# 1. The initial coefficients were initialized to zero.
#    Consequently, the 98.16% cost reduction measures
#    improvement relative to zero-valued predictions,
#    rather than improvement over a mean-salary benchmark.
#
# 2. Training RMSE does not establish generalization
#    performance on unseen observations.
#
# 3. Visual convergence does not confirm that gradient
#    descent reached the ordinary least squares minimum.
#
# 4. The learning rate and iteration count were selected
#    as initial experimental parameters rather than
#    empirically optimized hyperparameters.
#
# 5. The dataset is synthetic. Estimated relationships
#    should not be generalized to real-world employees
#    without independent validation.


# 12. Subsequent Research Direction ----------------------------
#
# The next experimental phase will investigate:
#
#   1. Learning rate sensitivity.
#   2. Scaled versus unscaled feature representations.
#   3. Optimization efficiency.
#   4. Numerical stability and divergence.
#   5. Convergence relative to ordinary least squares.
#
# These experiments will establish whether alternative
# optimization configurations can achieve comparable
# or improved convergence with fewer iterations.

# 13. Export Model Results -------------------------------------

model_summary <- tibble(
  Algorithm = "Batch Gradient Descent",
  Learning_Rate = gd_model$learning_rate,
  Iterations = gd_model$iterations,
  Training_Observations = nrow(X_train_scaled),
  Parameters = ncol(X_train_scaled),
  Initial_MSE = initial_cost,
  Final_MSE = final_cost,
  Cost_Reduction_Pct = cost_reduction,
  Training_RMSE = sqrt(final_cost)
)

coefficient_summary <- tibble(
  Parameter = names(gd_model$coefficients),
  Coefficient = as.numeric(gd_model$coefficients)
)

write_csv(
  model_summary,
  "results/initial_model_summary.csv"
)

write_csv(
  coefficient_summary,
  "results/initial_model_coefficients.csv"
)

write_csv(
  convergence_data,
  "results/initial_convergence_history.csv"
)
