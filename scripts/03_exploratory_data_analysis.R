# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 03_exploratory_data_analysis.R
# Purpose: Explore salary distributions and predictor relationships
# ============================================================

# 1. Load Libraries -------------------------------------------

library(readxl)
library(tidyverse)
library(scales)

# 2. Import Data ----------------------------------------------

hr_data <- read_excel("data/HR_Data.xlsx")

# 3. Salary Distribution --------------------------------------

ggplot(hr_data, aes(x = Average_Salary)) +
  geom_histogram(
    bins = 30,
    fill = "#217D87",
    color = "white"
  ) +
  scale_x_continuous(labels = scales::label_dollar()) +
  labs(
    title = "Employee Salary Distribution",
    x = "Average Salary",
    y = "Employee Count"
  ) +
  theme_minimal()
ggsave(
  "figures/salary_distribution.png",
  width = 10,
  height = 6,
  dpi = 300
)

# 4. Salary vs. Tenure ----------------------------------------

ggplot(hr_data, aes(x = Tenure_Years, y = Average_Salary)) +
  geom_point(alpha = 0.4, color = "#217D87") +
  geom_smooth(method = "lm", color = "#17324F") +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(
    title = "Relationship Between Tenure and Salary",
    x = "Tenure (Years)",
    y = "Average Salary"
  ) +
  theme_minimal()
ggsave(
  "figures/salary_by_tenure.png",
  width = 10,
  height = 6,
  dpi = 300
)

# 5. Salary by Occupation -------------------------------------

ggplot(
  hr_data,
  aes(
    x = reorder(Occupation, Average_Salary, FUN = median),
    y = Average_Salary
  )
) +
  geom_boxplot(fill = "#217D87", alpha = 0.7) +
  coord_flip() +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(
    title = "Salary Distribution by Occupation",
    x = NULL,
    y = "Average Salary"
  ) +
  theme_minimal()
ggsave(
  "figures/salary_by_occupation.png",
  width = 12,
  height = 7,
  dpi = 300
)

# 6. Salary by Work Arrangement -------------------------------

ggplot(
  hr_data,
  aes(x = Work_Arrangement, y = Average_Salary)
) +
  geom_boxplot(fill = "#217D87", alpha = 0.7) +
  scale_y_continuous(labels = scales::label_dollar()) +
  labs(
    title = "Salary Distribution by Work Arrangement",
    x = "Work Arrangement",
    y = "Average Salary"
  ) +
  theme_minimal()
ggsave(
  "figures/salary_by_work_arrangement.png",
  width = 10,
  height = 6,
  dpi = 300
)

# 7. Analysis and Discussion of Results -----------------------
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
# While several observations were identified at the upper
# end of the salary distribution, no observations were
# removed. Higher salaries may represent legitimate
# differences across occupations and levels of experience.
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
# The increasing dispersion of salaries at higher tenure
# levels also suggests potential heteroscedasticity, which
# will be further assessed through residual analysis.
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


# 8. Modeling Framework ---------------------------------------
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


# 9. Limitations ----------------------------------------------
#
# The visualizations provide preliminary evidence of
# relationships between the independent variables and
# employee compensation. However, visual differences do
# not independently establish statistical significance
# or predictive performance.
#
# Additionally, EDA was conducted on the full dataset prior
# to partitioning. As such, the testing dataset is not
# entirely independent of the initial feature selection
# process. Subsequent model selection and optimization
# will be restricted to the training dataset.
