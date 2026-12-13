# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 03_exploratory_data_analysis.R
# Purpose: Explore salary distributions and predictor relationships
# ============================================================


# 1. Load Libraries -------------------------------------------

source("scripts/01_data_import.R")
library(scales)


# 2. Import Data ----------------------------------------------




# 3. Establish Visualization Theme ----------------------------
#
# A consistent visualization theme was established to
# facilitate the interpretation and presentation of
# exploratory and subsequent statistical findings.

eda_theme <- theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(
      face = "bold",
      color = "#17324F"
    ),
    panel.grid.minor = element_blank(),
    plot.caption = element_text(
      size = 10,
      color = "#64748B"
    ),
    plot.margin = margin(15, 15, 15, 15)
  )


# 4. Salary Distribution --------------------------------------
#
# A histogram was developed to assess the distribution
# of employee compensation, including its central
# tendency, dispersion, and potential skewness.

salary_distribution_plot <- ggplot(
  hr_data,
  aes(x = Average_Salary)
) +
  geom_histogram(
    bins = 30,
    fill = "#217D87",
    color = "white"
  ) +
  geom_vline(
    xintercept = mean(hr_data$Average_Salary),
    color = "#17324F",
    linetype = "dashed",
    linewidth = 0.9
  ) +
  geom_vline(
    xintercept = median(hr_data$Average_Salary),
    color = "#B58A43",
    linetype = "dotted",
    linewidth = 0.9
  ) +
  scale_x_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Employee Salary Distribution",
    subtitle = paste(
      scales::comma(nrow(hr_data)),
      "Synthetic Employee Records"
    ),
    x = "Average Salary",
    y = "Employee Count",
    caption = paste0(
      "Dashed line: Mean (",
      scales::dollar(
        mean(hr_data$Average_Salary),
        accuracy = 1
      ),
      ").\nDotted line: Median (",
      scales::dollar(
        median(hr_data$Average_Salary),
        accuracy = 1
      ),
      ")."
    )
  ) +
  eda_theme

print(salary_distribution_plot)


# 5. Salary vs. Tenure ----------------------------------------
#
# A scatterplot and fitted linear regression line were
# developed to assess the direction, strength, and
# general form of the relationship between employee
# tenure and compensation.

tenure_correlation <- cor(
  hr_data$Tenure_Years,
  hr_data$Average_Salary
)

salary_tenure_plot <- ggplot(
  hr_data,
  aes(
    x = Tenure_Years,
    y = Average_Salary
  )
) +
  geom_point(
    alpha = 0.4,
    color = "#217D87"
  ) +
  geom_smooth(
    method = "lm",
    formula = y ~ x,
    color = "#17324F",
    fill = "#94A3B8",
    se = TRUE
  ) +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Relationship Between Tenure and Salary",
    subtitle = paste0(
      "Pearson Correlation: ",
      round(tenure_correlation, 3)
    ),
    x = "Tenure (Years)",
    y = "Average Salary",
    caption = paste(
      "Shaded region represents the 95%",
      "confidence interval for the fitted mean."
    )
  ) +
  eda_theme

print(salary_tenure_plot)


# 6. Salary by Occupation -------------------------------------
#
# Occupational salary distributions were assessed using
# boxplots to facilitate comparisons of central tendency,
# dispersion, and observations beyond the boxplot whiskers.
#
# Occupational categories were ordered according to their
# respective median salaries.

salary_occupation_plot <- ggplot(
  hr_data,
  aes(
    x = reorder(
      Occupation,
      Average_Salary,
      FUN = median
    ),
    y = Average_Salary
  )
) +
  geom_boxplot(
    fill = "#217D87",
    alpha = 0.7,
    outlier.alpha = 0.5
  ) +
  coord_flip() +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Salary Distribution by Occupation",
    subtitle = paste(
      n_distinct(hr_data$Occupation),
      "Occupational Categories"
    ),
    x = NULL,
    y = "Average Salary",
    caption = paste(
      "Occupational categories ordered",
      "by median salary."
    )
  ) +
  eda_theme

print(salary_occupation_plot)


# 7. Salary by Work Arrangement -------------------------------
#
# Salary distributions were compared across hybrid,
# on-site, and remote work arrangements to assess
# potential differences in employee compensation.

salary_arrangement_plot <- ggplot(
  hr_data,
  aes(
    x = Work_Arrangement,
    y = Average_Salary
  )
) +
  geom_boxplot(
    fill = "#217D87",
    alpha = 0.7,
    outlier.alpha = 0.5
  ) +
  scale_y_continuous(
    labels = scales::label_dollar()
  ) +
  labs(
    title = "Salary Distribution by Work Arrangement",
    subtitle = "Hybrid, On-site, and Remote Employees",
    x = "Work Arrangement",
    y = "Average Salary"
  ) +
  eda_theme

print(salary_arrangement_plot)


# 8. Export Exploratory Visualizations ------------------------
#
# Each visualization was assigned to an explicitly
# defined plot object prior to exporting.
#
# This approach ensures consistency between the
# generated visualizations and their corresponding
# filenames, regardless of the order in which the
# script is executed.

ggsave(
  filename = "figures/salary_distribution.png",
  plot = salary_distribution_plot,
  width = 10,
  height = 6,
  dpi = 300,
  bg = "white"
)

ggsave(
  filename = "figures/salary_by_tenure.png",
  plot = salary_tenure_plot,
  width = 10,
  height = 6,
  dpi = 300,
  bg = "white"
)

ggsave(
  filename = "figures/salary_by_occupation.png",
  plot = salary_occupation_plot,
  width = 12,
  height = 7,
  dpi = 300,
  bg = "white"
)

ggsave(
  filename = "figures/salary_by_work_arrangement.png",
  plot = salary_arrangement_plot,
  width = 10,
  height = 6,
  dpi = 300,
  bg = "white"
)


# 9. Verify Exported Visualizations ---------------------------
#
# The presence and file sizes of the exported
# visualizations were assessed to verify that the
# expected output files were generated.

expected_eda_files <- c(
  "figures/salary_distribution.png",
  "figures/salary_by_tenure.png",
  "figures/salary_by_occupation.png",
  "figures/salary_by_work_arrangement.png"
)

eda_export_verification <- tibble(
  File = expected_eda_files,
  Exists = file.exists(expected_eda_files),
  Size_KB = round(
    file.info(expected_eda_files)$size / 1024,
    2
  )
)

print(
  eda_export_verification,
  n = Inf,
  width = Inf
)

stopifnot(
  all(eda_export_verification$Exists),
  all(eda_export_verification$Size_KB > 0)
)

cat("\nAll exploratory visualizations exported.\n")


# 10. Analysis and Discussion of Results ----------------------
#
# Exploratory data analysis was conducted to assess the
# distribution of employee compensation and its relationship
# with tenure, occupation, and work arrangement.
#
# Salary Distribution:
#
# The distribution of employee salaries demonstrated a
# positive skew, with the majority of observations falling
# below approximately $120,000 and a smaller proportion
# extending beyond $200,000.
#
# This finding aligns with the descriptive statistics, in
# which the mean salary ($97,278) exceeded the median
# salary ($89,643).
#
# Reference lines representing the mean and median were
# incorporated into the salary distribution visualization
# to further illustrate this relationship.
#
# While several observations were identified at the upper
# end of the salary distribution, no observations were
# removed. Higher salaries may represent legitimate
# differences across occupations and levels of experience
# within the synthetic dataset.
#
# Tenure and Salary:
#
# The scatterplot revealed a positive relationship between
# employee tenure and compensation, consistent with the
# previously calculated Pearson correlation of 0.625.
#
# While salary generally increased with tenure, substantial
# variation was observed among employees with similar levels
# of experience. This suggests that tenure alone may not
# sufficiently explain differences in employee compensation.
#
# Differences in salary dispersion across tenure levels
# also suggest potential heteroscedasticity, which will
# be further assessed through residual analysis.
#
# Occupation and Salary:
#
# Compensation varied considerably across the 11 occupational
# categories. CIS Managers demonstrated the highest median
# salary, followed by Computer Network Architects.
#
# Computer Support Specialists demonstrated the lowest median
# salary, while Web Designers and Web Developers exhibited
# relatively similar salary distributions.
#
# These findings support the inclusion of occupation as an
# independent variable and suggest that occupational
# characteristics may explain a substantial proportion of
# the variation in employee compensation.
#
# Work Arrangement and Salary:
#
# Hybrid employees demonstrated a slightly higher median
# salary and greater salary dispersion than on-site and
# remote employees.
#
# However, considerable overlap was observed across all
# three distributions, suggesting that work arrangement
# may offer limited predictive value relative to tenure
# and occupation.
#
# Work arrangement will be retained for subsequent modeling
# to determine whether its inclusion improves predictive
# performance when controlling for other variables.


# 11. Modeling Framework --------------------------------------
#
# Based on the findings from EDA, three model specifications
# will be evaluated:
#
# Model 1: Tenure
# Model 2: Tenure + Occupation
# Model 3: Tenure + Occupation + Work Arrangement
#
# This progressive approach will allow for an assessment
# of the incremental predictive contribution of each
# independent variable.
#
# Each specification will be optimized using batch gradient
# descent and compared against an ordinary least squares
# (OLS) regression model.


# 12. Limitations ---------------------------------------------
#
# The visualizations provide preliminary evidence of
# relationships between the independent variables and
# employee compensation. However, visual differences do
# not independently establish statistical significance,
# causality, or predictive performance.
#
# Additionally, EDA was conducted on the full dataset prior
# to partitioning. As such, the testing dataset is not
# entirely independent of the initial feature selection
# process. Subsequent model selection and optimization
# will be restricted to the training dataset.
#
# Furthermore, the dataset consists of synthetic employee
# records. Consequently, the observed relationships may
# reflect assumptions incorporated during the data
# generation process rather than relationships observed
# within an actual employee population.
#
# As such, the findings should be interpreted within the
# context of demonstrating statistical learning and
# optimization techniques rather than establishing
# generalizable conclusions regarding employee compensation.


 salary_summary <- hr_data %>% summarise(Records = n(), Mean = mean(Average_Salary), Median = median(Average_Salary), SD = sd(Average_Salary), Minimum = min(Average_Salary), Maximum = max(Average_Salary))
project_table(salary_summary, "eda_salary_summary", "Employee Compensation Summary")
write_csv(salary_summary, "results/eda_salary_summary.csv")
