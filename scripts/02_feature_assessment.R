# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 02_feature_assessment.R
# Purpose: Assess candidate predictors and variable relationships
# ============================================================

# 1. Load Data -----------------------------------------------------

source("scripts/01_data_import.R")



# 2. Categorical Variable Levels -----------------------------------

table(hr_data$Occupation)
table(hr_data$Department)
table(hr_data$Seniority)
table(hr_data$Work_Arrangement)

# 3. Assess Potential Redundancy -----------------------------------

# Occupation vs. Department
table(hr_data$Occupation, hr_data$Department)

# Seniority vs. Tenure
hr_data %>%
  group_by(Seniority) %>%
  summarise(
    Count = n(),
    Min_Tenure = min(Tenure_Years),
    Mean_Tenure = mean(Tenure_Years),
    Max_Tenure = max(Tenure_Years),
    .groups = "drop"
  )

# 4. Numerical Correlations ----------------------------------------

hr_data %>%
  select(
    Average_Salary,
    Tenure_Years,
    Distance_From_Home
  ) %>%
  cor() %>%
  round(3)

# 5. Analysis and Discussion of Results -----------------------
#
# Prior to model development, an assessment of the independent
# variables was conducted to identify potential predictors of
# employee compensation, redundant information, and sources
# of multicollinearity.
#
# Pearson correlation coefficients were calculated for the
# three numerical variables. Employee tenure demonstrated a
# moderately strong positive correlation (0.625) with average
# salary, while distance from home demonstrated a negligible
# correlation (0.014).
#
# These findings suggest that tenure may serve as a meaningful
# predictor of employee compensation. Distance from home,
# however, demonstrated little evidence of a marginal linear
# relationship with salary.
#
# Further analysis revealed a structural relationship between
# occupation and department. Each of the 11 occupations was
# mapped exclusively to one of seven departments, consistent
# with the original synthetic data generation methodology.
#
# Including both variables in a multiple linear regression
# model would introduce perfect multicollinearity under
# standard dummy variable encoding. Occupation was retained
# because it provides a more granular representation of
# employee roles and responsibilities.
#
# A similar relationship was observed between tenure and
# seniority. Mean tenure increased from 0.527 years among
# entry-level employees to 14.3 years among lead employees.
# The observed tenure ranges align with the original
# construction of seniority using tenure-based thresholds.
#
# Tenure was retained for the initial model to preserve
# continuous numerical information. Seniority may be evaluated
# in subsequent analyses to determine whether compensation
# follows a nonlinear or stepwise relationship.


# 6. Feature Selection Rationale ------------------------------
#
# The initial model will utilize three independent variables:
#
#   1. Tenure_Years
#   2. Occupation
#   3. Work_Arrangement
#
# Average_Salary will serve as the dependent variable.
#
# Employee identifiers and names were excluded because they
# serve identification purposes rather than representing
# meaningful predictors of compensation.
#
# Age group, gender, race, and ethnicity were excluded from
# the primary predictive model to maintain a focus on
# occupational and organizational characteristics. These
# variables may be used in subsequent analyses to assess
# potential disparities in model performance.
#
# The exclusion of demographic variables does not, in itself,
# ensure that the resulting model is free from bias.


# 7. Limitations ----------------------------------------------
#
# Correlation coefficients measure linear relationships and
# do not establish causality. A negligible correlation does
# not necessarily indicate that a variable has no predictive
# value when evaluated alongside other independent variables.
#
# Additionally, occupation was used during the original
# construction of employee salaries. Its predictive value
# may therefore reflect relationships intentionally embedded
# within the synthetic dataset rather than independently
# discovered compensation patterns.

# Quantify structural redundancy rather than relying on visual inspection.
occupation_mapping <- hr_data %>% group_by(Occupation) %>% summarise(Departments = n_distinct(Department), .groups = "drop")
project_table(occupation_mapping, "occupation_mapping", "Occupation-to-Department Mapping")
correlation_summary <- hr_data %>% select(Average_Salary, Tenure_Years, Distance_From_Home) %>% cor() %>% as.data.frame() %>% tibble::rownames_to_column("Variable") %>% as_tibble()
project_table(correlation_summary, "feature_correlations", "Pearson Correlations")
write_csv(correlation_summary, "results/feature_correlations.csv")
# Full-data exploration informed the fixed model specification; the holdout is not fully blind.
