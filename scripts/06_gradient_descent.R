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
  project_theme

print(convergence_plot)

# 8. Save Visualization --------------------------------------

ggsave(
  filename = "figures/gradient_descent_convergence.png",
  plot = convergence_plot,
  width = 10,
  height = 6,
  dpi = 300
)

# 9. Analysis and Discussion of Results -----------------------
#
# Batch gradient descent was implemented from scratch in R
# as a method for optimizing a multiple linear regression
# model to predict employee compensation.
#
# The initial model utilized a learning rate of 0.01 and
# 5,000 iterations to estimate 14 regression coefficients
# across 800 training observations.
#
# Mean Squared Error (MSE) was employed as the cost function,
# with all regression coefficients initially assigned a
# value of zero.
#
# Following optimization, MSE decreased from 10,900,008,418
# to 200,958,301, representing a reduction of 98.16%.
# The resulting training RMSE was $14,175.98.
#
# The convergence plot revealed a substantial reduction
# in the cost function during the initial iterations,
# followed by gradual improvement and apparent stabilization.
#
# The majority of the cost reduction occurred within the
# first 200 iterations, with further improvements observed
# through approximately 1,000 iterations.
#
# These findings suggest that a learning rate of 0.01
# provides a stable optimization process for the
# standardized design matrix. However, additional
# experimentation is necessary to determine whether
# comparable results can be achieved with fewer iterations.


# 10. Coefficient Interpretation ------------------------------
#
# The estimated intercept ($97,248.37) corresponds to
# the mean salary of the training dataset, as all
# independent variable columns were centered during
# standardization.
#
# Employee tenure demonstrated a positive coefficient
# of $23,653.64, suggesting that a one-standard-deviation
# increase in tenure is associated with an estimated
# increase of $23,653.64 in salary when controlling for
# occupation and work arrangement.
#
# All occupational coefficients were negative under the
# reference coding of CIS Manager, consistent with the
# compensation differences observed during EDA.
#
# Computer Support Specialists demonstrated the largest
# negative standardized occupational coefficient
# (-$31,636.17).
#
# Comparatively, on-site (-$224.59) and remote (-$1,207.53)
# work arrangements demonstrated relatively small
# standardized coefficients.
#
# These findings suggest that tenure and occupation may
# provide greater predictive value than work arrangement.
# However, the incremental contribution of each variable
# will be assessed through subsequent model comparisons.
#
# Because the dummy variables were standardized, their
# coefficients do not directly represent salary differences
# between occupational or work arrangement categories.
# Further interpretation will require transforming the
# coefficients back to their original scale.


# 11. Limitations ----------------------------------------------
#
# While the initial model demonstrated a substantial
# reduction in MSE, the reported improvement was calculated
# relative to coefficients initialized at zero rather than
# a conventional mean-salary prediction benchmark.
#
# As such, the 98.16% reduction should be interpreted as
# an improvement in optimization rather than as a measure
# of predictive accuracy.
#
# Additionally, the training RMSE of $14,175.98 does not
# establish the model's ability to generalize to unseen
# observations.
#
# Although the convergence plot suggests that the cost
# function stabilized, visual inspection alone does not
# confirm that the algorithm reached the global minimum.
#
# The synthetic nature of the dataset also limits the
# extent to which estimated relationships can be
# generalized to actual employee compensation practices.


# 12. Subsequent Research Direction ----------------------------
#
# To further evaluate the effectiveness of batch gradient
# descent, subsequent experiments will assess the impact
# of varying learning rates and feature standardization
# on the optimization process.
#
# Ordinary least squares will serve as a mathematical
# benchmark for determining how closely gradient descent
# approaches the minimum achievable cost.
#
# These experiments will provide insight into the
# relationship between learning rate selection, convergence
# efficiency, numerical stability, and computational
# performance.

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

stopifnot(isTRUE(all.equal(final_cost, compute_cost(X_train_scaled, y_train, gd_model$coefficients))))
project_table(model_summary, "initial_model_scorecard", "Batch Gradient Descent Baseline")
project_animation(convergence_data %>% filter(Iteration <= 1000) %>% mutate(Series = "Baseline: 0.01"), "gradient_descent_learning.gif", "How Gradient Descent Learns", "First 1,000 iterations")
