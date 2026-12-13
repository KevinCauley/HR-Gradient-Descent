# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 07_learning_rate_experiment.R
# Purpose: Assess learning rate sensitivity, feature scaling,
#          numerical stability, and optimization efficiency
# ============================================================


# 1. Research Objective --------------------------------------
#
# This experimental phase seeks to assess the extent to
# which learning rate selection and feature standardization
# influence the convergence of batch gradient descent.
#
# Both standardized and unstandardized design matrices
# will be evaluated to determine whether differences in
# feature magnitude influence optimization efficiency
# and numerical stability.
#
# Ordinary least squares (OLS) will serve as a mathematical
# benchmark for assessing the effectiveness of each
# optimization configuration.


# 2. Load Gradient Descent Algorithm -------------------------

source("scripts/06_gradient_descent.R")


# 3. Define Experimental Parameters --------------------------

learning_rates <- c(
  0.0001,
  0.001,
  0.01,
  0.1,
  0.5,
  1.0
)

feature_sets <- list(
  Scaled = X_train_scaled,
  Unscaled = X_train
)

iterations <- 5000

convergence_tolerance <- 0.001


# 4. Establish OLS Benchmark ---------------------------------

ols_fit <- lm.fit(
  x = X_train_scaled,
  y = y_train
)

ols_mse <- mean(ols_fit$residuals^2)

ols_rmse <- sqrt(ols_mse)

cat("OLS Benchmark MSE:", ols_mse, "\n")
cat("OLS Benchmark RMSE:", ols_rmse, "\n")


# 5. Assess Theoretical Learning Rate Stability --------------
#
# The Hessian matrix represents the second-order derivatives
# of the MSE cost function with respect to the regression
# coefficients.
#
# Eigenvalue analysis was selected as a means of assessing
# the numerical conditioning of each design matrix and
# establishing the theoretical upper bound for a stable
# learning rate.

assess_stability <- function(X) {
  
  n <- nrow(X)
  
  hessian <- (2 / n) * crossprod(X)
  
  eigenvalues <- eigen(
    hessian,
    symmetric = TRUE,
    only.values = TRUE
  )$values
  
  lambda_max <- max(eigenvalues)
  lambda_min <- min(eigenvalues)
  
  stopifnot(lambda_min > 0)
  
  tibble(
    Max_Eigenvalue = lambda_max,
    Min_Eigenvalue = lambda_min,
    Condition_Number = lambda_max / lambda_min,
    Max_Stable_Learning_Rate = 2 / lambda_max,
    Optimal_Fixed_Learning_Rate =
      2 / (lambda_max + lambda_min)
  )
}

stability_summary <- bind_rows(
  lapply(feature_sets, assess_stability),
  .id = "Scaling"
)

print(stability_summary, width = Inf)


# 6. Establish Theoretical Expectations -----------------------

theoretical_results <- expand_grid(
  Scaling = names(feature_sets),
  Learning_Rate = learning_rates
) %>%
  left_join(
    stability_summary,
    by = "Scaling"
  ) %>%
  mutate(
    Expected_Behavior = case_when(
      Learning_Rate < Max_Stable_Learning_Rate ~
        "Stable",
      TRUE ~ "Outside Stability Range"
    )
  ) %>%
  select(
    Scaling,
    Learning_Rate,
    Max_Stable_Learning_Rate,
    Expected_Behavior
  )

print(
  theoretical_results,
  n = Inf,
  width = Inf
)

# 7. Analysis and Discussion of Theoretical Results ----------
#
# Prior to conducting the learning rate experiments, ordinary
# least squares (OLS) was employed to establish a mathematical
# benchmark for assessing the convergence of batch gradient
# descent.
#
# The OLS regression model produced an MSE of approximately
# 200,958,300 and an RMSE of $14,175.98. Comparatively, the
# initial gradient descent model produced an MSE of
# approximately 200,958,301 and an equivalent RMSE when
# rounded to two decimal places.
#
# The negligible difference between the two optimization
# methods suggests that the initial implementation of batch
# gradient descent successfully approached the global minimum
# of the MSE cost function.
#
# To further assess the impact of feature standardization,
# eigenvalue analysis was conducted using the Hessian matrices
# associated with the standardized and unstandardized
# design matrices.
#
# The unstandardized representation demonstrated a Hessian
# condition number of approximately 2,831. Following
# standardization, the condition number decreased to 14.0,
# representing a reduction of approximately 99.51%.
#
# These findings suggest that standardization substantially
# improved the numerical conditioning of the optimization
# problem by reducing differences in curvature across the
# parameter space.
#
# Furthermore, the theoretical learning rate stability
# upper bound increased from 0.0470 to 0.728 following
# standardization, representing an approximately 15.49-fold
# increase.
#
# Of the six proposed learning rates, five fell within
# the theoretical stability range for the standardized
# design matrix, compared to three for the unstandardized
# design matrix.
#
# As such, the theoretical findings support the hypothesis
# that feature standardization improves numerical
# conditioning and expands the range of learning rates
# suitable for batch gradient descent.
#
# Subsequent experimentation will assess the extent to
# which these theoretical findings align with the observed
# convergence behavior of each optimization configuration.


# 8. Limitations of Theoretical Assessment -------------------
#
# While eigenvalue analysis establishes the theoretical
# conditions under which batch gradient descent converges,
# it does not establish whether convergence will occur
# within the predetermined allocation of 5,000 iterations.
#
# Additionally, improvements in numerical conditioning
# should not be interpreted as improvements in predictive
# accuracy.
#
# Both feature representations describe the same linear
# regression model and, when fully optimized, should
# produce equivalent salary predictions.
#
# The primary benefit of standardization in this context
# is therefore associated with optimization efficiency
# and numerical stability.

# 9. Initialize Experimental Result Storage ------------------

experiment_results <- list()
convergence_results <- list()
experiment_models <- list()


# 10. Conduct Learning Rate Experiments ----------------------
#
# Each experimental configuration utilizes the same
# training observations, coefficient initialization,
# cost function, and iteration allocation.
#
# Convergence is operationally defined as achieving an
# MSE within 0.1% of the OLS minimum.

target_mse <- ols_mse * (1 + convergence_tolerance)

for (scaling in names(feature_sets)) {
  
  for (rate in learning_rates) {
    
    X <- feature_sets[[scaling]]
    
    experiment_name <- paste(scaling, rate, sep = "_")
    
    cat("Running:", experiment_name, "\n")
    
    start_time <- proc.time()[["elapsed"]]
    
    fit <- tryCatch(
      gradient_descent(
        X = X,
        y = y_train,
        learning_rate = rate,
        iterations = iterations
      ),
      error = function(e) e
    )
    
    elapsed_time <-
      proc.time()[["elapsed"]] - start_time
    
    if (inherits(fit, "error")) {
      
      experiment_results[[experiment_name]] <- tibble(
        Scaling = scaling,
        Learning_Rate = rate,
        Final_MSE = NA_real_,
        RMSE = NA_real_,
        OLS_Gap_Pct = NA_real_,
        Iterations_to_Tolerance = NA_integer_,
        Runtime_Seconds = elapsed_time,
        Status = "Failed",
        Error_Message = conditionMessage(fit)
      )
      
    } else {
      
      final_mse <- tail(fit$cost_history, 1)
      
      ols_gap_pct <-
        ((final_mse - ols_mse) / ols_mse) * 100
      
      within_tolerance <- which(
        fit$cost_history <= target_mse
      )
      
      convergence_iteration <- if (
        length(within_tolerance) > 0
      ) {
        within_tolerance[1] - 1L
      } else {
        NA_integer_
      }
      
      status <- case_when(
        final_mse <= target_mse ~ "Converged",
        final_mse > fit$cost_history[1] ~ "Unstable",
        TRUE ~ "Not Converged"
      )
      
      experiment_results[[experiment_name]] <- tibble(
        Scaling = scaling,
        Learning_Rate = rate,
        Final_MSE = final_mse,
        RMSE = sqrt(final_mse),
        OLS_Gap_Pct = ols_gap_pct,
        Iterations_to_Tolerance = convergence_iteration,
        Runtime_Seconds = elapsed_time,
        Status = status,
        Error_Message = NA_character_
      )
      
      convergence_results[[experiment_name]] <- tibble(
        Scaling = scaling,
        Learning_Rate = factor(
          rate,
          levels = learning_rates
        ),
        Iteration = 0:iterations,
        Cost = fit$cost_history
      )
      
      experiment_models[[experiment_name]] <- fit
    }
  }
}


# 11. Consolidate Experimental Results -----------------------

experiment_summary <- bind_rows(experiment_results)

experiment_history <- bind_rows(convergence_results)

experiment_summary <- experiment_summary %>%
  left_join(
    theoretical_results,
    by = c("Scaling", "Learning_Rate")
  )

print(
  experiment_summary,
  n = Inf,
  width = Inf
)


# 12. Rank Converged Configurations ---------------------------

convergence_ranking <- experiment_summary %>%
  filter(Status == "Converged") %>%
  arrange(Iterations_to_Tolerance, Final_MSE) %>%
  select(
    Scaling,
    Learning_Rate,
    Iterations_to_Tolerance,
    Final_MSE,
    RMSE,
    OLS_Gap_Pct
  )

print(
  convergence_ranking,
  n = Inf,
  width = Inf
)

# 13. Visualize Learning Rate Performance --------------------
#
# A logarithmic transformation was applied to the vertical
# axis to facilitate comparisons across configurations
# exhibiting substantial differences in MSE.

learning_rate_plot <- ggplot(
  experiment_history,
  aes(
    x = Iteration,
    y = Cost,
    color = Learning_Rate
  )
) +
  geom_line(linewidth = 0.9) +
  geom_hline(
    yintercept = ols_mse,
    linetype = "dashed",
    color = "#17324F"
  ) +
  facet_wrap(~ Scaling) +
  scale_y_log10(
    labels = scales::label_scientific()
  ) +
  coord_cartesian(
    ylim = c(ols_mse * 0.9, 1e12)
  ) +
  labs(
    title = "Learning Rate and Feature Standardization",
    subtitle = "Batch Gradient Descent Optimization",
    x = "Iteration",
    y = "Mean Squared Error (Log Scale)",
    color = "Learning Rate",
    caption = paste(
      "Dashed line represents the OLS minimum.",
      "Failed configurations omitted."
    )
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold")
  )

print(learning_rate_plot)


# 14. Export Experimental Results ----------------------------

write_csv(
  stability_summary,
  "results/theoretical_stability_summary.csv"
)

write_csv(
  theoretical_results,
  "results/theoretical_learning_rate_results.csv"
)

write_csv(
  experiment_summary,
  "results/learning_rate_experiment.csv"
)

write_csv(
  experiment_history,
  "results/learning_rate_convergence_history.csv"
)

write_csv(
  convergence_ranking,
  "results/convergence_ranking.csv"
)

ggsave(
  filename = "figures/learning_rate_comparison.png",
  plot = learning_rate_plot,
  width = 12,
  height = 7,
  dpi = 300
)

# 15. Analysis and Discussion of Experimental Results --------
#
# To assess the impact of learning rate selection and feature
# standardization on batch gradient descent, 12 experimental
# configurations were evaluated using six learning rates
# across two feature representations.
#
# Of the 12 configurations, three satisfied the established
# convergence criterion, five remained above the convergence
# threshold following 5,000 iterations, and four exhibited
# numerical divergence.
#
# All three configurations that achieved convergence utilized
# standardized features, with learning rates of 0.01, 0.1,
# and 0.5.
#
# Comparatively, none of the unstandardized configurations
# achieved convergence within the predetermined allocation
# of 5,000 iterations.
#
# The empirical findings aligned with the theoretical
# stability assessment. All eight configurations within
# their respective theoretical stability ranges completed
# the optimization process without numerical divergence.
#
# Conversely, all four configurations outside their
# respective stability ranges exhibited numerical
# divergence.
#
# These findings provide empirical support for the use of
# eigenvalue analysis as a means of assessing learning
# rate stability prior to model optimization.


# Optimization Efficiency -------------------------------------
#
# Of the three configurations that achieved convergence,
# the standardized representation with a learning rate
# of 0.5 demonstrated the greatest optimization efficiency.
#
# This configuration satisfied the established convergence
# criterion within 37 iterations, compared to 190 iterations
# for a learning rate of 0.1 and 1,909 iterations for a
# learning rate of 0.01.
#
# Increasing the learning rate from 0.01 to 0.5 reduced
# the number of iterations required to satisfy the
# convergence criterion by approximately 98.06%.
#
# Despite differences in convergence efficiency, all three
# configurations achieved a final training RMSE of
# approximately $14,175.98, consistent with the ordinary
# least squares benchmark.
#
# As such, the primary benefit associated with increasing
# the learning rate was an improvement in optimization
# efficiency rather than predictive accuracy.


# Impact of Feature Standardization ---------------------------
#
# The convergence plot revealed substantial differences
# in optimization behavior between the standardized and
# unstandardized feature representations.
#
# At learning rates of 0.001 and 0.01, the standardized
# configurations demonstrated greater reductions in MSE
# than their unstandardized counterparts.
#
# Furthermore, standardization allowed for the successful
# implementation of learning rates of 0.1 and 0.5, both
# of which resulted in numerical divergence when applied
# to the unstandardized design matrix.
#
# These findings align with the theoretical assessment,
# in which standardization reduced the Hessian condition
# number by approximately 99.51% and increased the
# theoretical learning rate stability upper bound by
# a factor of approximately 15.49.
#
# Interestingly, at a learning rate of 0.0001, the
# unstandardized configuration achieved a slightly lower
# final MSE than the standardized configuration.
#
# Neither configuration, however, satisfied the established
# convergence criterion.
#
# This finding suggests that while standardization improves
# numerical conditioning and expands the range of stable
# learning rates, its benefits may vary depending on the
# selected learning rate and iteration allocation.

# 16. Assessment of Research Hypotheses -----------------------
#
# H1: Smaller learning rates require more iterations
#     to converge.
#
# The findings support H1. Among the standardized
# configurations, smaller learning rates were associated
# with slower convergence, with the two smallest learning
# rates failing to satisfy the convergence criterion
# within 5,000 iterations.
#
#
# H2: Appropriately selected learning rates improve
#     convergence efficiency.
#
# The findings support H2. Increasing the learning rate
# from 0.01 to 0.5 reduced the number of iterations
# required to satisfy the convergence criterion from
# 1,909 to 37 without a meaningful difference in final
# training MSE.
#
#
# H3: Excessively large learning rates introduce
#     numerical instability.
#
# The findings support H3. All four configurations
# exceeding their respective theoretical stability
# thresholds exhibited numerical divergence.
#
#
# H4: Feature standardization improves numerical
#     conditioning and expands the range of stable
#     learning rates.
#
# Both the theoretical and empirical findings support H4.
# Standardization substantially reduced the Hessian
# condition number and allowed for the successful
# implementation of larger learning rates.
#
# Furthermore, all configurations that satisfied the
# convergence criterion utilized standardized features.
#
# Collectively, these findings demonstrate the importance
# of feature representation and learning rate selection
# when implementing gradient-based optimization methods.

# 17. Limitations ---------------------------------------------
#
# While the experimental findings support the proposed
# research hypotheses, several limitations should be
# considered when interpreting the results.
#
# First, convergence was operationally defined as achieving
# an MSE within 0.1% of the ordinary least squares minimum.
# Alternative convergence criteria may influence the
# relative performance of the experimental configurations.
#
# Second, all successful configurations were executed for
# 5,000 iterations, regardless of when the convergence
# criterion was satisfied.
#
# As such, the observed reductions in iterations required
# to converge should not be interpreted as equivalent
# reductions in computational runtime.
#
# Third, the experimental design was limited to six
# predetermined learning rates. While a learning rate
# of 0.5 demonstrated the greatest convergence efficiency
# among the evaluated configurations, it does not
# necessarily represent the most efficient learning rate
# for this optimization problem.
#
# Fourth, convergence histories associated with numerical
# divergence were not retained by the current gradient
# descent implementation.
#
# Consequently, the convergence plot does not provide a
# visual representation of the four failed configurations.
#
# Finally, the findings are specific to the design matrices,
# cost function, and synthetic dataset utilized throughout
# this project. The observed stability thresholds should
# not be generalized to other optimization problems
# without further mathematical and empirical assessment.

# 18. Subsequent Research Direction ---------------------------
#
# The findings from the learning rate experiments provide
# a foundation for further investigation into the
# computational efficiency of batch gradient descent.
#
# Subsequent experimentation will evaluate the theoretically
# optimal fixed learning rates derived from the eigenvalues
# of the Hessian matrices.
#
# Additionally, an early stopping mechanism will be
# implemented to terminate optimization once a predefined
# convergence criterion has been satisfied.
#
# This will allow for a more direct assessment of the
# relationship between learning rate selection, iteration
# requirements, and computational runtime.
#
# Following optimization, the estimated regression
# coefficients will be compared against the ordinary
# least squares solution to further assess the numerical
# accuracy of the gradient descent implementation.
#
# The final phase of model development will assess
# predictive performance using the previously established
# testing dataset.