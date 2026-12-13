# ============================================================
# EMPLOYEE COMPENSATION PREDICTION USING GRADIENT DESCENT
#
# Script 10: Research Synthesis and Conclusions
#
# Author: Kevin Cauley
#
# Purpose:
# Consolidate statistical, computational, and predictive
# findings into a comprehensive research synthesis.
#
# This script utilizes previously validated research outputs
# rather than conducting additional modeling experiments.
# ============================================================


# 1. Load Required Libraries ----------------------------------

library(tidyverse)
library(scales)
library(gt)

options(pillar.sigfig = 6)


# 2. Establish Output Directories -----------------------------

dir.create("results", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)
dir.create("reports", showWarnings = FALSE)


# 3. Research Objectives --------------------------------------
#
# The primary objective of this research was to investigate
# the effectiveness of batch gradient descent in estimating
# employee compensation through multiple linear regression.
#
# Secondary objectives included examining the influence of
# feature standardization, learning rate selection, theoretical
# optimization, and convergence-based early stopping.
#
# The final objective was to determine whether computational
# efficiency could be improved while maintaining comparable
# predictive performance to ordinary least squares (OLS).

research_objectives <- tibble(
  Objective_ID = paste0("RO", 1:6),
  
  Research_Objective = c(
    "Assess the suitability of gradient descent for employee compensation prediction.",
    "Evaluate the influence of feature standardization on numerical stability.",
    "Examine the relationship between learning rate selection and convergence.",
    "Evaluate theoretical learning rate optimization and early stopping.",
    "Compare gradient descent predictive performance with ordinary least squares.",
    "Assess preliminary generalizability and practical HR implications."
  )
)

print(research_objectives, n = Inf, width = Inf)


# 4. Import Previously Validated Research Outputs -------------
#
# Previously exported results are utilized to preserve the
# numerical findings established during Scripts 01-09.
#
# No models are refitted and no runtime benchmarks are repeated.

research_sources <- c(
  optimization_parameters =
    "optimization_parameters.csv",
  
  optimization_summary =
    "optimization_summary.csv",
  
  optimization_scorecard =
    "optimization_scorecard.csv",
  
  preferred_configuration =
    "optimization_preferred_configuration.csv",
  
  runtime_summary =
    "optimization_runtime_summary.csv",
  
  runtime_efficiency =
    "optimization_runtime_efficiency.csv",
  
  learning_rate_contribution =
    "optimization_learning_rate_contribution.csv",
  
  optimization_validation =
    "optimization_efficiency_validation.csv",
  
  coefficient_agreement =
    "evaluation_coefficient_agreement.csv",
  
  predictive_comparison =
    "evaluation_predictive_comparison.csv",
  
  training_metrics =
    "evaluation_training_metrics.csv",
  
  testing_metrics =
    "evaluation_testing_metrics.csv",
  
  generalization =
    "evaluation_generalization.csv",
  
  residual_summary =
    "evaluation_residual_summary.csv",
  
  occupation_residuals =
    "evaluation_occupation_residuals.csv",
  
  tenure_residuals =
    "evaluation_tenure_residuals.csv",
  
  evaluation_hypotheses =
    "evaluation_hypothesis_results.csv",
  
  evaluation_validation =
    "evaluation_validation.csv",
  
  metadata_validation =
    "evaluation_metadata_validation.csv",
  
  evaluation_export_summary =
    "evaluation_export_summary.csv",
  
  evaluation_research_summary =
    "evaluation_research_summary.csv"
)

research_source_validation <- tibble(
  Source = names(research_sources),
  File = unname(research_sources),
  Path = file.path("results", unname(research_sources))
) %>%
  mutate(
    Exists = file.exists(Path),
    File_Size_Bytes = file.info(Path)$size,
    Valid = Exists &
      !is.na(File_Size_Bytes) &
      File_Size_Bytes > 0
  )

print(
  research_source_validation,
  n = Inf,
  width = Inf
)

stopifnot(all(research_source_validation$Valid))

research_data <- purrr::map(
  research_sources,
  function(file) {
    readr::read_csv(
      file.path("results", file),
      show_col_types = FALSE
    )
  }
)

cat("\nAll research sources successfully imported.\n")


# 5. Establish Research Reference Configurations ---------------
#
# The theoretically optimized configuration was selected
# during the optimization refinement stage using training
# convergence and computational runtime.
#
# Testing performance was subsequently assessed in Script 09.

baseline_name <- "Original Baseline"
optimized_name <- "Theoretical Optimized"
ols_name <- "Ordinary Least Squares"
mean_name <- "Mean Salary Benchmark"

select_reference <- function(data, column, value) {
  
  stopifnot(column %in% names(data))
  
  selected <- data %>%
    filter(.data[[column]] == value)
  
  if (nrow(selected) != 1) {
    stop(
      paste(
        "Expected one reference observation for:",
        value,
        "- Found:",
        nrow(selected)
      )
    )
  }
  
  selected
}

baseline_optimization <- select_reference(
  research_data$optimization_summary,
  "Configuration",
  baseline_name
)

optimized_optimization <- select_reference(
  research_data$optimization_summary,
  "Configuration",
  optimized_name
)

baseline_runtime <- select_reference(
  research_data$runtime_summary,
  "Configuration",
  baseline_name
)

optimized_runtime <- select_reference(
  research_data$runtime_summary,
  "Configuration",
  optimized_name
)

optimized_training <- select_reference(
  research_data$training_metrics,
  "Model",
  optimized_name
)

optimized_testing <- select_reference(
  research_data$testing_metrics,
  "Model",
  optimized_name
)

ols_testing <- select_reference(
  research_data$testing_metrics,
  "Model",
  ols_name
)

mean_testing <- select_reference(
  research_data$testing_metrics,
  "Model",
  mean_name
)

optimized_generalization <- select_reference(
  research_data$generalization,
  "Model",
  optimized_name
)

stopifnot(
  nrow(research_data$preferred_configuration) == 1,
  research_data$preferred_configuration$Configuration ==
    optimized_name
)


# 6. Establish Consolidated Research Measures -----------------
#
# Research measures are calculated directly from previously
# exported numerical results to avoid hard-coded conclusions.

iteration_reduction_pct <- (
  1 -
    optimized_optimization$Iterations_Completed /
    baseline_optimization$Iterations_Completed
) * 100

convergence_reduction_pct <- (
  1 -
    optimized_optimization$Iterations_to_Tolerance /
    baseline_optimization$Iterations_to_Tolerance
) * 100

runtime_reduction_pct <- (
  1 -
    optimized_runtime$Median_Runtime_MS /
    baseline_runtime$Median_Runtime_MS
) * 100

runtime_speedup <- (
  baseline_runtime$Median_Runtime_MS /
    optimized_runtime$Median_Runtime_MS
)

testing_rmse_difference <- (
  optimized_testing$RMSE -
    ols_testing$RMSE
)

testing_rmse_difference_pct <- (
  testing_rmse_difference /
    ols_testing$RMSE
) * 100

benchmark_improvement_pct <- (
  1 -
    optimized_testing$RMSE /
    mean_testing$RMSE
) * 100

generalization_gap <- (
  optimized_testing$RMSE -
    optimized_training$RMSE
)

generalization_gap_pct <- (
  generalization_gap /
    optimized_training$RMSE
) * 100

hypotheses_supported <- sum(
  research_data$evaluation_hypotheses$Supported
)

hypotheses_total <- nrow(
  research_data$evaluation_hypotheses
)

format_currency <- function(x) {
  scales::dollar(x, accuracy = 0.01)
}

format_pct <- function(x, accuracy = 0.01) {
  paste0(
    scales::number(x, accuracy = accuracy),
    "%"
  )
}

format_number <- function(x, accuracy = 1) {
  scales::number(x, accuracy = accuracy)
}


# 7. Consolidated Research Scorecard ---------------------------

research_scorecard <- tibble(
  Research_Domain = c(
    rep("Computational Efficiency", 7),
    rep("Predictive Performance", 7),
    rep("Generalizability", 3),
    rep("Research Validation", 2)
  ),
  
  Measure = c(
    "Original executed iterations",
    "Optimized executed iterations",
    "Executed iteration reduction",
    "Iterations-to-tolerance reduction",
    "Original median runtime",
    "Optimized median runtime",
    "Median runtime speedup",
    
    "Optimized testing RMSE",
    "OLS testing RMSE",
    "Additional testing RMSE",
    "Relative testing RMSE difference",
    "Optimized testing MAE",
    "Optimized testing R-squared",
    "Improvement over mean benchmark",
    
    "Optimized training RMSE",
    "Relative training/testing RMSE gap",
    "Mean testing residual",
    
    "Evaluation hypotheses supported",
    "Analytical validation checks passed"
  ),
  
  Result = c(
    format_number(
      baseline_optimization$Iterations_Completed
    ),
    
    format_number(
      optimized_optimization$Iterations_Completed
    ),
    
    format_pct(iteration_reduction_pct),
    
    format_pct(convergence_reduction_pct),
    
    paste0(
      format_number(
        baseline_runtime$Median_Runtime_MS,
        0.01
      ),
      " ms"
    ),
    
    paste0(
      format_number(
        optimized_runtime$Median_Runtime_MS,
        0.01
      ),
      " ms"
    ),
    
    paste0(
      format_number(runtime_speedup, 0.1),
      "x"
    ),
    
    format_currency(optimized_testing$RMSE),
    
    format_currency(ols_testing$RMSE),
    
    format_currency(testing_rmse_difference),
    
    format_pct(
      testing_rmse_difference_pct,
      0.0001
    ),
    
    format_currency(optimized_testing$MAE),
    
    format_number(
      optimized_testing$R_Squared,
      0.0001
    ),
    
    format_pct(benchmark_improvement_pct),
    
    format_currency(optimized_training$RMSE),
    
    format_pct(generalization_gap_pct),
    
    format_currency(
      optimized_testing$Mean_Residual
    ),
    
    paste(
      hypotheses_supported,
      "of",
      hypotheses_total
    ),
    
    paste(
      sum(research_data$evaluation_validation$Passed),
      "of",
      nrow(research_data$evaluation_validation)
    )
  )
)

print(research_scorecard, n = Inf, width = Inf)


# 8. Research Objective Evaluation ----------------------------

research_objective_results <- tibble(
  Objective_ID = paste0("RO", 1:6),
  
  Finding = c(
    paste0(
      "Gradient descent produced a testing R-squared of ",
      format_number(
        optimized_testing$R_Squared,
        0.0001
      ),
      " and reduced RMSE by ",
      format_pct(benchmark_improvement_pct),
      " relative to the mean salary benchmark."
    ),
    
    paste(
      "Feature standardization improved numerical",
      "conditioning and expanded the stable learning",
      "rate range during learning rate experimentation."
    ),
    
    paste(
      "Learning rate selection substantially influenced",
      "convergence efficiency. Rates exceeding the",
      "theoretical stability boundary produced divergence",
      "in the configurations examined."
    ),
    
    paste0(
      "The theoretically optimized configuration ",
      "reduced executed iterations by ",
      format_pct(iteration_reduction_pct),
      " and median runtime by ",
      format_pct(runtime_reduction_pct),
      "."
    ),
    
    paste0(
      "Optimized testing RMSE differed from OLS by ",
      format_currency(testing_rmse_difference),
      ", representing a relative difference of ",
      format_pct(
        testing_rmse_difference_pct,
        0.0001
      ),
      "."
    ),
    
    paste0(
      "The relative training/testing RMSE gap was ",
      format_pct(generalization_gap_pct),
      ", providing preliminary evidence of comparable ",
      "performance across the established partitions."
    )
  ),
  
  Interpretation = c(
    "Substantial predictive value within the synthetic dataset.",
    "Standardization improved optimization geometry.",
    "Learning rate selection is essential to stable convergence.",
    "Early stopping reduced unnecessary iterative computation.",
    "Computational efficiency was achieved with limited predictive degradation.",
    "External generalizability remains unestablished."
  ),
  
  Evidence_Source = c(
    "Script 09: Model Evaluation",
    "Script 07: Learning Rate Experimentation",
    "Script 07: Learning Rate Experimentation",
    "Script 08: Optimization Refinement",
    "Script 09: Model Evaluation",
    "Script 09: Model Evaluation"
  )
) %>%
  left_join(
    research_objectives,
    by = "Objective_ID"
  ) %>%
  select(
    Objective_ID,
    Research_Objective,
    Finding,
    Interpretation,
    Evidence_Source
  )

print(
  research_objective_results,
  n = Inf,
  width = Inf
)


# 9. Consolidated Hypothesis Evaluation -----------------------
#
# Evaluation hypotheses are interpreted descriptively.
#
# Threshold satisfaction does not constitute formal statistical
# significance, population-level equivalence, or causal evidence.

research_hypotheses <- research_data$evaluation_hypotheses %>%
  mutate(
    Evaluation_Approach = "Descriptive threshold assessment",
    
    Interpretation = if_else(
      Supported,
      "Observed results satisfied the established research criterion.",
      "Observed results did not satisfy the established research criterion."
    )
  )

print(
  research_hypotheses,
  n = Inf,
  width = Inf
)


# 10. Practical Human Resource Implications --------------------
#
# Predictive compensation modeling may provide exploratory
# decision-support capabilities within HR analytics.
#
# Findings from synthetic data should not be interpreted as
# validated recommendations for individual compensation decisions.

hr_business_implications <- tibble(
  Application = c(
    "Compensation Benchmarking",
    "Workforce Planning",
    "Compensation Budgeting",
    "Salary Anomaly Identification",
    "Computational Efficiency",
    "Responsible HR Analytics"
  ),
  
  Potential_Value = c(
    "Estimate expected compensation conditional on modeled workforce characteristics.",
    "Explore potential compensation requirements associated with workforce composition.",
    "Support preliminary salary expenditure scenarios and budget planning.",
    "Identify observations with substantial differences between actual and predicted salaries for further investigation.",
    "Reduce unnecessary iterative computation in repeated gradient-based modeling workflows.",
    "Provide a transparent methodological framework for evaluating predictive performance and model limitations."
  ),
  
  Required_Safeguard = c(
    "Validate against representative compensation data and external labor market benchmarks.",
    "Account for organizational structure, labor demand, and changing workforce conditions.",
    "Incorporate uncertainty, benefits, inflation, and additional compensation components.",
    "Investigate contextual explanations before interpreting residuals as compensation anomalies.",
    "Include optimization setup costs and compare alternative solvers before deployment.",
    "Conduct fairness, privacy, legal, and governance assessments before operational use."
  )
)

print(
  hr_business_implications,
  n = Inf,
  width = Inf
)


# 11. Research Limitations ------------------------------------

research_limitations <- tibble(
  Limitation_ID = paste0("L", 1:10),
  
  Limitation = c(
    "Synthetic Data",
    "Sample Size",
    "Single Data Partition",
    "Exploratory Feature Assessment",
    "Linear Model Specification",
    "OLS-Dependent Early Stopping",
    "Runtime Benchmarking Scope",
    "Descriptive Hypothesis Evaluation",
    "Compensation Fairness",
    "Predictive Uncertainty"
  ),
  
  Description = c(
    "The dataset represents synthetic employee observations rather than verified organizational compensation records.",
    
    "The analysis was conducted using 1,000 observations, limiting conclusions regarding computational scalability.",
    
    "Predictive evaluation utilized one 80/20 training/testing partition rather than repeated resampling.",
    
    "Exploratory feature assessment preceded partitioning and may have indirectly informed model specification.",
    
    "The regression model assumes an additive linear relationship between encoded predictors and compensation.",
    
    "The early stopping threshold depends on the training OLS objective and is not a validation-based regularization procedure.",
    
    "Runtime measurements are environment-specific and exclude OLS benchmark calculation and theoretical learning rate derivation.",
    
    "Research hypotheses were evaluated using descriptive numerical thresholds rather than formal statistical equivalence tests.",
    
    "Occupational residual analysis does not establish demographic fairness or compensation equity.",
    
    "Point predictions were evaluated without constructing individual prediction intervals."
  ),
  
  Research_Implication = c(
    "External validity remains unestablished.",
    "Large-scale performance remains unknown.",
    "Performance estimates may depend on partition composition.",
    "Testing performance should not be described as entirely independent of exploratory model development.",
    "Nonlinear relationships and interactions may remain unrepresented.",
    "The method requires an independently established optimization benchmark.",
    "Observed speedups do not represent complete end-to-end computational savings.",
    "Threshold satisfaction does not establish statistical significance.",
    "The model is unsuitable for automated individual compensation decisions without additional assessment.",
    "Uncertainty surrounding individual salary estimates remains unquantified."
  )
)

print(
  research_limitations,
  n = Inf,
  width = Inf
)


# 12. Future Research Opportunities ---------------------------

future_research <- tibble(
  Research_Area = c(
    "External Validation",
    "Repeated Resampling",
    "Alternative Optimization Algorithms",
    "Scalability Assessment",
    "Alternative Model Specifications",
    "Predictive Uncertainty",
    "Responsible Compensation Analytics"
  ),
  
  Proposed_Investigation = c(
    "Evaluate predictive performance using representative organizational compensation data.",
    
    "Conduct repeated cross-validation with feature assessment and preprocessing contained within training folds.",
    
    "Compare batch gradient descent with stochastic gradient descent, mini-batch gradient descent, momentum, and adaptive optimization methods.",
    
    "Investigate computational efficiency across increasing sample sizes and predictor dimensionality, including optimization setup costs.",
    
    "Evaluate interaction effects, nonlinear relationships, and regularized regression models.",
    
    "Develop and assess prediction intervals and uncertainty quantification procedures.",
    
    "Investigate subgroup performance, compensation fairness, privacy, and governance requirements."
  )
)

print(future_research, n = Inf, width = Inf)


# 13. Establish Research Visualization Theme ------------------

research_navy <- "#17324F"
research_teal <- "#217D87"
research_slate <- "#64748B"
research_light <- "#DCEBF0"
research_gold <- "#B58A43"

research_theme <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(
      size = 17,
      face = "bold",
      color = research_navy
    ),
    
    plot.subtitle = element_text(
      size = 11,
      color = research_slate,
      margin = margin(b = 12)
    ),
    
    plot.caption = element_text(
      size = 9,
      color = research_slate,
      hjust = 0
    ),
    
    axis.title = element_text(
      face = "bold",
      color = research_navy
    ),
    
    axis.text = element_text(
      color = research_slate
    ),
    
    panel.grid.minor = element_blank(),
    
    plot.background = element_rect(
      fill = "white",
      color = NA
    ),
    
    plot.margin = margin(15, 25, 15, 15)
  )


# 14. Research Synthesis Visualizations ------------------------


# 14A. Computational Optimization Achievement ----------------

iteration_synthesis <- tibble(
  Configuration = c(
    "Original Baseline",
    "Theoretical Optimized"
  ),
  
  Iterations = c(
    baseline_optimization$Iterations_Completed,
    optimized_optimization$Iterations_Completed
  )
) %>%
  mutate(
    Configuration = factor(
      Configuration,
      levels = rev(c(
        "Original Baseline",
        "Theoretical Optimized"
      ))
    )
  )

p_research_iterations <- ggplot(
  iteration_synthesis,
  aes(
    x = Iterations,
    y = Configuration,
    fill = Configuration
  )
) +
  geom_col(
    width = 0.55,
    show.legend = FALSE
  ) +
  
  geom_text(
    aes(label = comma(Iterations)),
    hjust = -0.15,
    color = research_navy,
    fontface = "bold",
    size = 5
  ) +
  
  scale_fill_manual(
    values = c(
      "Original Baseline" = research_slate,
      "Theoretical Optimized" = research_teal
    )
  ) +
  
  scale_x_continuous(
    labels = label_comma(),
    expand = expansion(mult = c(0, 0.18))
  ) +
  
  labs(
    title = "Computational Optimization Achievement",
    
    subtitle = paste0(
      format_pct(iteration_reduction_pct),
      " reduction in executed gradient descent iterations"
    ),
    
    x = "Executed Iterations",
    y = NULL,
    
    caption = paste(
      "Comparison of fixed-iteration baseline and",
      "theoretically optimized early stopping."
    )
  ) +
  
  research_theme

print(p_research_iterations)


# 14B. Predictive Performance Comparison -----------------------

predictive_synthesis <- tibble(
  Model = c(
    "Mean Salary Benchmark",
    "Ordinary Least Squares",
    "Theoretical Optimized"
  ),
  
  RMSE = c(
    mean_testing$RMSE,
    ols_testing$RMSE,
    optimized_testing$RMSE
  )
) %>%
  mutate(
    Model = factor(
      Model,
      levels = rev(c(
        "Mean Salary Benchmark",
        "Ordinary Least Squares",
        "Theoretical Optimized"
      ))
    )
  )

p_research_prediction <- ggplot(
  predictive_synthesis,
  aes(
    x = RMSE,
    y = Model,
    fill = Model
  )
) +
  
  geom_col(
    width = 0.55,
    show.legend = FALSE
  ) +
  
  geom_text(
    aes(label = dollar(RMSE, accuracy = 0.01)),
    hjust = -0.12,
    size = 4.2,
    fontface = "bold",
    color = research_navy
  ) +
  
  scale_fill_manual(
    values = c(
      "Mean Salary Benchmark" = research_slate,
      "Ordinary Least Squares" = research_navy,
      "Theoretical Optimized" = research_teal
    )
  ) +
  
  scale_x_continuous(
    labels = label_dollar(
      scale = 0.001,
      suffix = "K"
    ),
    expand = expansion(mult = c(0, 0.25))
  ) +
  
  labs(
    title = "Held-Out Predictive Performance",
    
    subtitle = paste0(
      "Optimized gradient descent improved upon the mean ",
      "benchmark by ",
      format_pct(benchmark_improvement_pct)
    ),
    
    x = "Testing RMSE",
    y = NULL,
    
    caption = paste(
      "Evaluation conducted on 200 synthetic testing",
      "observations. Lower RMSE indicates better performance."
    )
  ) +
  
  research_theme

print(p_research_prediction)


# 14C. Computational and Predictive Trade-Off -----------------

tradeoff_synthesis <- research_data$optimization_scorecard %>%
  select(
    Configuration,
    Median_Runtime_MS
  ) %>%
  inner_join(
    research_data$testing_metrics %>%
      select(Model, RMSE),
    
    by = c("Configuration" = "Model")
  ) %>%
  mutate(
    Testing_RMSE_Difference_Pct =
      (RMSE - ols_testing$RMSE) /
      ols_testing$RMSE * 100,
    
    Preferred = Configuration == optimized_name
  )

stopifnot(nrow(tradeoff_synthesis) == 5)

p_research_tradeoff <- ggplot(
  tradeoff_synthesis,
  
  aes(
    x = Median_Runtime_MS,
    y = Testing_RMSE_Difference_Pct,
    color = Preferred
  )
) +
  
  geom_hline(
    yintercept = 0,
    linetype = "dashed",
    color = research_slate
  ) +
  
  geom_point(
    size = 5,
    alpha = 0.85
  ) +
  
  geom_text(
    data = tradeoff_synthesis %>%
      filter(
        Configuration %in% c(
          baseline_name,
          optimized_name,
          "Experimental Optimized"
        )
      ),
    
    aes(label = Configuration),
    nudge_y = 0.035,
    size = 3.5,
    check_overlap = TRUE,
    show.legend = FALSE
  ) +
  
  scale_color_manual(
    values = c(
      "FALSE" = research_slate,
      "TRUE" = research_teal
    ),
    
    labels = c(
      "FALSE" = "Alternative Configuration",
      "TRUE" = "Preferred Configuration"
    )
  ) +
  
  scale_x_log10(
    labels = label_number(
      accuracy = 0.1,
      suffix = " ms"
    ),
    expand = expansion(mult = c(0.12, 0.18))
  ) +
  
  scale_y_continuous(
    labels = label_number(
      accuracy = 0.01,
      suffix = "%"
    ),
    expand = expansion(mult = c(0.12, 0.25))
  ) +
  
  labs(
    title = "Computational Efficiency and Predictive Accuracy",
    
    subtitle = paste0(
      format_pct(iteration_reduction_pct),
      " fewer iterations with a ",
      format_pct(
        testing_rmse_difference_pct,
        0.0001
      ),
      " relative testing RMSE increase"
    ),
    
    x = "Median Optimization Runtime (Log Scale)",
    y = "Testing RMSE Difference Relative to OLS",
    color = NULL,
    
    caption = paste(
      "Runtime excludes optimization setup costs.",
      "Testing RMSE was calculated independently",
      "using the held-out partition."
    )
  ) +
  
  research_theme +
  
  theme(
    legend.position = "bottom"
  )

print(p_research_tradeoff)


# 14D. Training and Testing Performance ------------------------

generalization_synthesis <- tibble(
  Partition = factor(
    c("Training", "Testing"),
    levels = c("Training", "Testing")
  ),
  
  RMSE = c(
    optimized_training$RMSE,
    optimized_testing$RMSE
  )
)

p_research_generalization <- ggplot(
  generalization_synthesis,
  
  aes(
    x = Partition,
    y = RMSE,
    fill = Partition
  )
) +
  
  geom_col(
    width = 0.5,
    show.legend = FALSE
  ) +
  
  geom_text(
    aes(label = dollar(RMSE, accuracy = 0.01)),
    vjust = -0.7,
    fontface = "bold",
    color = research_navy,
    size = 5
  ) +
  
  scale_fill_manual(
    values = c(
      "Training" = research_navy,
      "Testing" = research_teal
    )
  ) +
  
  scale_y_continuous(
    labels = label_dollar(
      scale = 0.001,
      suffix = "K"
    ),
    
    expand = expansion(mult = c(0, 0.18))
  ) +
  
  labs(
    title = "Preliminary Model Generalizability",
    
    subtitle = paste0(
      "Relative training/testing RMSE gap: ",
      format_pct(generalization_gap_pct)
    ),
    
    x = NULL,
    y = "Root Mean Squared Error",
    
    caption = paste(
      "Results are conditional on a single 80/20",
      "synthetic data partition."
    )
  ) +
  
  research_theme

print(p_research_generalization)


# 15. Publication-Ready Research Tables ------------------------

research_table_style <- function(table) {
  
  table %>%
    tab_options(
      table.font.names = c("Arial", "sans-serif"),
      table.font.size = px(13),
      
      heading.background.color = research_navy,
      
      column_labels.background.color =
        research_light,
      
      column_labels.font.weight = "bold",
      
      row.striping.include_table_body = TRUE,
      
      row.striping.background_color = "#F3F7FA",
      
      table.border.top.color = research_navy,
      
      table.border.bottom.color = research_navy,
      
      data_row.padding = px(8)
    ) %>%
    
    tab_style(
      style = cell_text(color = "white"),
      locations = cells_title()
    )
}


# 15A. Consolidated Research Scorecard -------------------------

gt_research_scorecard <- research_scorecard %>%
  
  gt(groupname_col = "Research_Domain") %>%
  
  tab_header(
    title = md("**Consolidated Research Scorecard**"),
    
    subtitle = paste(
      "Employee Compensation Prediction",
      "Using Gradient Descent"
    )
  ) %>%
  
  cols_label(
    Measure = "Research Measure",
    Result = "Observed Result"
  ) %>%
  
  tab_style(
    style = cell_text(
      weight = "bold",
      color = research_teal
    ),
    
    locations = cells_body(
      columns = Result
    )
  ) %>%
  
  research_table_style()

gt_research_scorecard


# 15B. Research Objective Findings ----------------------------

gt_research_objectives <- research_objective_results %>%
  
  select(
    Objective_ID,
    Research_Objective,
    Finding,
    Interpretation
  ) %>%
  
  gt() %>%
  
  tab_header(
    title = md("**Research Objective Evaluation**"),
    
    subtitle = "Consolidated Statistical Learning Findings"
  ) %>%
  
  cols_label(
    Objective_ID = "ID",
    Research_Objective = "Research Objective",
    Finding = "Observed Finding",
    Interpretation = "Interpretation"
  ) %>%
  
  research_table_style()

gt_research_objectives


# 15C. Research Hypothesis Scorecard ---------------------------

gt_research_hypotheses <- research_hypotheses %>%
  
  select(
    Hypothesis,
    Objective,
    Criterion,
    Observed_Result,
    Conclusion
  ) %>%
  
  gt() %>%
  
  tab_header(
    title = md("**Evaluation Hypothesis Scorecard**"),
    
    subtitle = paste(
      hypotheses_supported,
      "of",
      hypotheses_total,
      "hypotheses descriptively supported"
    )
  ) %>%
  
  cols_label(
    Observed_Result = "Observed Result"
  ) %>%
  
  tab_source_note(
    source_note = paste(
      "Hypotheses were assessed using descriptive",
      "thresholds rather than formal significance tests."
    )
  ) %>%
  
  research_table_style()

gt_research_hypotheses


# 15D. Practical HR Implications ------------------------------

gt_research_implications <- hr_business_implications %>%
  
  gt() %>%
  
  tab_header(
    title = md("**Practical HR Analytics Implications**"),
    
    subtitle = "Potential Applications and Required Safeguards"
  ) %>%
  
  cols_label(
    Potential_Value = "Potential Business Value",
    Required_Safeguard = "Required Safeguard"
  ) %>%
  
  research_table_style()

gt_research_implications


# 15E. Research Limitations -----------------------------------

gt_research_limitations <- research_limitations %>%
  
  gt() %>%
  
  tab_header(
    title = md("**Research Limitations**"),
    
    subtitle = "Methodological and Interpretive Considerations"
  ) %>%
  
  cols_label(
    Limitation_ID = "ID",
    Research_Implication = "Research Implication"
  ) %>%
  
  research_table_style()

gt_research_limitations


# 16. Executive Research Summary ------------------------------
#
# The executive summary is dynamically constructed from
# validated research measures to maintain consistency between
# analytical outputs and the final research narrative.

executive_summary <- c(
  
  "# Employee Compensation Prediction Using Gradient Descent",
  
  "",
  "**Author:** Kevin Cauley",
  "",
  "## Executive Research Summary",
  "",
  
  paste(
    "This research investigated the application of batch",
    "gradient descent to multiple linear regression for",
    "employee compensation prediction. The analysis utilized",
    "1,000 synthetic employee observations and examined the",
    "influence of feature standardization, learning rate",
    "selection, theoretical optimization, and early stopping",
    "on computational and predictive performance."
  ),
  
  "",
  "## Research Methodology",
  "",
  
  paste(
    "The dataset was partitioned into 800 training and",
    "200 testing observations. The regression model utilized",
    "tenure, occupation, and work arrangement as predictors.",
    "Training-derived standardization parameters were applied",
    "to both partitions. Ordinary least squares provided",
    "a numerical and predictive reference benchmark."
  ),
  
  "",
  "## Computational Optimization Findings",
  "",
  
  paste0(
    "The original gradient descent implementation executed ",
    format_number(
      baseline_optimization$Iterations_Completed
    ),
    " iterations, whereas the theoretically optimized ",
    "configuration executed ",
    format_number(
      optimized_optimization$Iterations_Completed
    ),
    " iterations. This represented a ",
    format_pct(iteration_reduction_pct),
    " reduction in executed iterations."
  ),
  
  "",
  
  paste0(
    "Median optimization runtime decreased from ",
    format_number(
      baseline_runtime$Median_Runtime_MS,
      0.01
    ),
    " milliseconds to ",
    format_number(
      optimized_runtime$Median_Runtime_MS,
      0.01
    ),
    " milliseconds, corresponding to a ",
    format_number(runtime_speedup, 0.1),
    "-fold observed runtime speedup. These measurements ",
    "exclude optimization setup costs and are specific ",
    "to the benchmark environment."
  ),
  
  "",
  "## Predictive Performance",
  "",
  
  paste0(
    "The optimized gradient descent model achieved a ",
    "testing RMSE of ",
    format_currency(optimized_testing$RMSE),
    ", a testing MAE of ",
    format_currency(optimized_testing$MAE),
    ", and a testing R-squared of ",
    format_number(
      optimized_testing$R_Squared,
      0.0001
    ),
    ". The model reduced testing RMSE by ",
    format_pct(benchmark_improvement_pct),
    " relative to the mean salary benchmark."
  ),
  
  "",
  
  paste0(
    "Compared with ordinary least squares, the optimized ",
    "configuration produced an additional testing RMSE of ",
    format_currency(testing_rmse_difference),
    ", representing a relative difference of ",
    format_pct(
      testing_rmse_difference_pct,
      0.0001
    ),
    "."
  ),
  
  "",
  "## Preliminary Generalizability",
  "",
  
  paste0(
    "The optimized model achieved a training RMSE of ",
    format_currency(optimized_training$RMSE),
    " and a testing RMSE of ",
    format_currency(optimized_testing$RMSE),
    ". The relative RMSE gap of ",
    format_pct(generalization_gap_pct),
    " suggests comparable performance across the ",
    "established partitions, although external ",
    "generalizability remains unestablished."
  ),
  
  "",
  
  paste0(
    "The mean testing residual was ",
    format_currency(
      optimized_testing$Mean_Residual
    ),
    ". Residuals were defined as actual compensation ",
    "minus predicted compensation; positive mean ",
    "residuals indicate average underprediction."
  ),
  
  "",
  "## Research Hypothesis Evaluation",
  "",
  
  paste0(
    hypotheses_supported,
    " of ",
    hypotheses_total,
    " evaluation hypotheses satisfied their established ",
    "descriptive research criteria. These findings do not ",
    "constitute formal statistical significance or ",
    "population-level equivalence."
  ),
  
  "",
  "## Practical HR Implications",
  "",
  
  paste(
    "The methodology demonstrates potential applications",
    "in exploratory compensation benchmarking, workforce",
    "planning, compensation budgeting, and salary anomaly",
    "investigation. Operational implementation would",
    "require representative data, uncertainty assessment,",
    "fairness evaluation, and appropriate human oversight."
  ),
  
  "",
  "## Research Limitations",
  "",
  
  paste0(
    "- ",
    research_limitations$Limitation,
    ": ",
    research_limitations$Description
  ),
  
  "",
  "## Future Research",
  "",
  
  paste0(
    "- ",
    future_research$Research_Area,
    ": ",
    future_research$Proposed_Investigation
  ),
  
  "",
  "## Final Research Conclusion",
  "",
  
  paste0(
    "The findings demonstrate that theoretical learning ",
    "rate selection and convergence-based early stopping ",
    "can substantially reduce iterative computational ",
    "requirements while maintaining comparable predictive ",
    "performance within the investigated synthetic dataset. ",
    "Specifically, a ",
    format_pct(iteration_reduction_pct),
    " reduction in executed iterations was achieved with ",
    "a relative testing RMSE difference of ",
    format_pct(
      testing_rmse_difference_pct,
      0.0001
    ),
    " compared with ordinary least squares."
  ),
  
  "",
  
  paste(
    "The research contributes a reproducible demonstration",
    "of the relationship between optimization geometry,",
    "numerical convergence, computational efficiency, and",
    "predictive performance. The findings should be",
    "interpreted as methodological evidence rather than",
    "validated organizational compensation recommendations."
  )
)

cat(
  paste(executive_summary, collapse = "\n"),
  "\n"
)


# 17. Research Synthesis Validation ----------------------------
#
# Consolidated measures are independently checked against
# the previously exported research results.

research_validation <- tibble(
  Validation = c(
    "All required research sources available",
    "All optimization validation checks passed",
    "All analytical validation checks passed",
    "All employee metadata checks passed",
    "Preferred configuration reproduced",
    "Iteration reduction reproduced",
    "Training observation count",
    "Testing observation count",
    "Finite consolidated research measures",
    "Runtime speedup consistency",
    "Testing RMSE difference consistency",
    "Generalization gap consistency",
    "Complete research objective evaluation",
    "Complete evaluation hypothesis assessment",
    "Prior core export validation passed"
  ),
  
  Passed = c(
    all(research_source_validation$Valid),
    
    all(
      research_data$optimization_validation$Passed
    ),
    
    all(
      research_data$evaluation_validation$Passed
    ),
    
    all(
      research_data$metadata_validation$Passed
    ),
    
    research_data$preferred_configuration$Configuration ==
      optimized_name,
    
    isTRUE(all.equal(
      iteration_reduction_pct,
      optimized_optimization$Iteration_Reduction_Pct,
      tolerance = 1e-8
    )),
    
    optimized_training$Observations == 800,
    
    optimized_testing$Observations == 200,
    
    all(is.finite(c(
      iteration_reduction_pct,
      convergence_reduction_pct,
      runtime_reduction_pct,
      runtime_speedup,
      testing_rmse_difference,
      testing_rmse_difference_pct,
      benchmark_improvement_pct,
      generalization_gap_pct
    ))),
    
    isTRUE(all.equal(
      runtime_speedup,
      
      select_reference(
        research_data$runtime_efficiency,
        "Configuration",
        optimized_name
      )$Speedup_Factor,
      
      tolerance = 1e-8
    )),
    
    isTRUE(all.equal(
      testing_rmse_difference_pct,
      
      select_reference(
        research_data$predictive_comparison,
        "Model",
        optimized_name
      )$RMSE_Difference_Pct,
      
      tolerance = 1e-8
    )),
    
    isTRUE(all.equal(
      generalization_gap_pct,
      optimized_generalization$RMSE_Gap_Pct,
      tolerance = 1e-8
    )),
    
    nrow(research_objective_results) == 6 &&
      !anyNA(research_objective_results),
    
    nrow(research_hypotheses) == 4 &&
      !anyNA(research_hypotheses$Supported),
    
    all(
      research_data$evaluation_export_summary$Failed == 0
    )
  )
)

print(
  research_validation,
  n = Inf,
  width = Inf
)

stopifnot(all(research_validation$Passed))


# 18. Export Research Results ---------------------------------


# 18A. CSV Research Outputs -----------------------------------

research_exports <- list(
  research_source_validation =
    research_source_validation,
  
  research_objectives =
    research_objectives,
  
  research_scorecard =
    research_scorecard,
  
  research_objective_results =
    research_objective_results,
  
  research_hypothesis_synthesis =
    research_hypotheses,
  
  research_hr_implications =
    hr_business_implications,
  
  research_limitations =
    research_limitations,
  
  research_future_directions =
    future_research,
  
  research_efficiency_tradeoff =
    tradeoff_synthesis,
  
  research_validation =
    research_validation
)

purrr::iwalk(
  research_exports,
  
  function(data, name) {
    
    readr::write_csv(
      data,
      file.path(
        "results",
        paste0(name, ".csv")
      )
    )
  }
)


# 18B. Research Figures ---------------------------------------

research_figures <- list(
  research_iteration_reduction =
    p_research_iterations,
  
  research_predictive_performance =
    p_research_prediction,
  
  research_efficiency_tradeoff =
    p_research_tradeoff,
  
  research_generalizability =
    p_research_generalization
)

purrr::iwalk(
  research_figures,
  
  function(plot, name) {
    
    ggsave(
      filename = file.path(
        "figures",
        paste0(name, ".png")
      ),
      
      plot = plot,
      width = 11,
      height = 6.5,
      units = "in",
      dpi = 300,
      bg = "white"
    )
  }
)


# 18C. HTML Research Tables ------------------------------------

research_tables <- list(
  research_scorecard =
    gt_research_scorecard,
  
  research_objective_scorecard =
    gt_research_objectives,
  
  research_hypothesis_scorecard =
    gt_research_hypotheses,
  
  research_hr_implications =
    gt_research_implications,
  
  research_limitations =
    gt_research_limitations
)

purrr::iwalk(
  research_tables,
  
  function(table, name) {
    
    gt::gtsave(
      data = table,
      
      filename = file.path(
        "results",
        paste0(name, ".html")
      )
    )
  }
)


# 18D. Executive Research Summary -----------------------------

executive_summary_path <- file.path(
  "reports",
  "executive_research_summary.md"
)

writeLines(
  enc2utf8(executive_summary),
  con = executive_summary_path,
  useBytes = TRUE
)


# 19. Export Verification -------------------------------------

research_export_manifest <- bind_rows(
  
  tibble(
    Output_Type = "CSV",
    
    Path = file.path(
      "results",
      paste0(names(research_exports), ".csv")
    )
  ),
  
  tibble(
    Output_Type = "Figure",
    
    Path = file.path(
      "figures",
      paste0(names(research_figures), ".png")
    )
  ),
  
  tibble(
    Output_Type = "HTML",
    
    Path = file.path(
      "results",
      paste0(names(research_tables), ".html")
    )
  ),
  
  tibble(
    Output_Type = "Research Report",
    Path = executive_summary_path
  )
) %>%
  
  mutate(
    Exists = file.exists(Path),
    
    File_Size_Bytes = file.info(Path)$size,
    
    Valid = Exists &
      !is.na(File_Size_Bytes) &
      File_Size_Bytes > 0
  )


# 19A. CSV Structural Validation ------------------------------

research_csv_validation <- purrr::imap_dfr(
  research_exports,
  
  function(original, name) {
    
    path <- file.path(
      "results",
      paste0(name, ".csv")
    )
    
    imported <- readr::read_csv(
      path,
      show_col_types = FALSE
    )
    
    tibble(
      File = basename(path),
      
      Expected_Rows = nrow(original),
      Observed_Rows = nrow(imported),
      
      Expected_Columns = ncol(original),
      Observed_Columns = ncol(imported),
      
      Column_Names_Match = identical(
        names(original),
        names(imported)
      ),
      
      Passed =
        nrow(original) == nrow(imported) &&
        ncol(original) == ncol(imported) &&
        identical(
          names(original),
          names(imported)
        )
    )
  }
)

print(
  research_csv_validation,
  n = Inf,
  width = Inf
)


# 19B. Consolidated Export Summary ----------------------------

research_export_summary <- research_export_manifest %>%
  
  group_by(Output_Type) %>%
  
  summarize(
    Expected = n(),
    
    Successful = sum(Valid),
    
    Failed = sum(!Valid),
    
    Success_Pct = mean(Valid) * 100,
    
    .groups = "drop"
  )

print(
  research_export_manifest,
  n = Inf,
  width = Inf
)

print(
  research_export_summary,
  n = Inf,
  width = Inf
)

stopifnot(
  all(research_export_manifest$Valid),
  all(research_csv_validation$Passed),
  all(research_export_summary$Failed == 0)
)

write_csv(
  research_export_manifest,
  "results/research_export_manifest.csv"
)

write_csv(
  research_csv_validation,
  "results/research_csv_validation.csv"
)

write_csv(
  research_export_summary,
  "results/research_export_summary.csv"
)


# 20. Final Research Completion Summary ------------------------

cat("\n")
cat("============================================================\n")
cat(" RESEARCH SYNTHESIS AND CONCLUSIONS\n")
cat("============================================================\n\n")

cat(
  "Preferred Configuration:",
  optimized_name,
  "\n"
)

cat(
  "Optimized Learning Rate:",
  format_number(
    optimized_optimization$Learning_Rate,
    0.0001
  ),
  "\n"
)

cat(
  "Original Iterations:",
  format_number(
    baseline_optimization$Iterations_Completed
  ),
  "\n"
)

cat(
  "Optimized Iterations:",
  format_number(
    optimized_optimization$Iterations_Completed
  ),
  "\n"
)

cat(
  "Iteration Reduction:",
  format_pct(iteration_reduction_pct),
  "\n"
)

cat(
  "Median Runtime Speedup:",
  format_number(runtime_speedup, 0.1),
  "x\n"
)

cat(
  "Testing RMSE:",
  format_currency(optimized_testing$RMSE),
  "\n"
)

cat(
  "Testing MAE:",
  format_currency(optimized_testing$MAE),
  "\n"
)

cat(
  "Testing R-squared:",
  format_number(
    optimized_testing$R_Squared,
    0.0001
  ),
  "\n"
)

cat(
  "Testing RMSE Difference from OLS:",
  format_pct(
    testing_rmse_difference_pct,
    0.0001
  ),
  "\n"
)

cat(
  "Generalization Gap:",
  format_pct(generalization_gap_pct),
  "\n"
)

cat(
  "Evaluation Hypotheses Supported:",
  hypotheses_supported,
  "of",
  hypotheses_total,
  "\n"
)

cat(
  "Research Validation Checks Passed:",
  sum(research_validation$Passed),
  "of",
  nrow(research_validation),
  "\n"
)

cat(
  "Core Research Exports:",
  sum(research_export_manifest$Valid),
  "of",
  nrow(research_export_manifest),
  "\n"
)

cat(
  "Executive Summary:",
  executive_summary_path,
  "\n"
)

cat("\n")
cat("All research synthesis validation checks passed.\n")
cat("Analytical research development is complete.\n")
cat("============================================================\n")
