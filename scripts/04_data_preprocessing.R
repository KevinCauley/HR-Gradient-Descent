# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 04_data_preprocessing.R
# Purpose: Prepare and partition data for statistical learning
# ============================================================

# 1. Load Libraries -------------------------------------------

source("scripts/01_data_import.R")

# 2. Import Data ----------------------------------------------



# 3. Select Modeling Variables --------------------------------

model_data <- hr_data %>%
  select(
    Average_Salary,
    Tenure_Years,
    Occupation,
    Work_Arrangement
  ) %>%
  mutate(
    Occupation = as.factor(Occupation),
    Work_Arrangement = as.factor(Work_Arrangement)
  )

# 4. Set Random Seed ------------------------------------------

set.seed(42)

# 5. Create Training and Testing Datasets ---------------------

train_index <- sample(
  seq_len(nrow(model_data)),
  size = 0.80 * nrow(model_data),
  replace = FALSE
)

train_data <- model_data[train_index, ]
test_data <- model_data[-train_index, ]

# 6. Verify Dataset Dimensions --------------------------------

dim(train_data)
dim(test_data)

# 7. Compare Salary Distributions -----------------------------

summary(train_data$Average_Salary)
summary(test_data$Average_Salary)

# 8. Verify Categorical Representation ------------------------

table(train_data$Occupation)
table(test_data$Occupation)

table(train_data$Work_Arrangement)
table(test_data$Work_Arrangement)

# 9. Verify No Overlapping Row Indices ------------------------

test_index <- setdiff(
  seq_len(nrow(model_data)),
  train_index
)

length(intersect(train_index, test_index))

# 10. Methodology and Discussion of Results --------------------
#
# To evaluate the predictive performance of the regression
# models, the synthetic dataset was partitioned using an
# 80/20 train-test split, consistent with the validation
# framework employed in the original MRP.
#
# A random seed of 42 was established to ensure reproducibility
# across subsequent modeling and optimization experiments.
#
# Of the 1,000 employee records, 800 were allocated to the
# training dataset and 200 to the testing dataset.
#
# An assessment of the two partitions revealed similar
# descriptive statistics for employee compensation.
#
# The training dataset demonstrated a mean salary of $97,248
# and a median of $89,641, while the testing dataset
# demonstrated a mean of $97,399 and a median of $89,697.
#
# The difference in mean salary between the two datasets
# was approximately 0.16%.
#
# Additionally, all 11 occupational categories and three
# work arrangements were represented in both partitions.
# No overlapping row indices were identified.
#
# These findings support the use of the established
# partitions for model development and subsequent
# performance evaluation.


# 11. Validation Framework -------------------------------------
#
# The training dataset will be used for:
#
#   1. Feature engineering and standardization.
#   2. Model training and parameter estimation.
#   3. Learning rate experimentation.
#   4. Optimization and internal validation.
#   5. Model selection.
#
# The testing dataset will be reserved for final model
# performance evaluation.
#
# Model performance will be assessed using Mean Squared
# Error (MSE), Root Mean Squared Error (RMSE), Mean Absolute
# Error (MAE), and the coefficient of determination (R-squared).


# 12. Limitations ----------------------------------------------
#
# While the descriptive statistics suggest that the
# partitions contain similar salary distributions, a
# single random partition does not guarantee that all
# underlying relationships are equally represented.
#
# Furthermore, because both partitions originate from the
# same synthetic data generation process, testing performance
# will assess generalization within the synthetic environment
# rather than generalization to real-world workforce data.
# Validate partition integrity and category coverage before encoding.
stopifnot(length(intersect(train_index, test_index)) == 0,
          length(union(train_index, test_index)) == nrow(model_data),
          all(table(train_data$Occupation) > 0), all(table(test_data$Occupation) > 0),
          all(table(train_data$Work_Arrangement) > 0), all(table(test_data$Work_Arrangement) > 0))
partition_summary <- bind_rows(Training = train_data, Testing = test_data, .id = "Partition") %>% group_by(Partition) %>% summarise(Records = n(), Mean_Salary = mean(Average_Salary), Median_Salary = median(Average_Salary), SD = sd(Average_Salary), .groups = "drop")
project_table(partition_summary, "partition_summary", "Training and Testing Partitions")
write_csv(partition_summary, "results/partition_summary.csv")
# Earlier full-data EDA informed predictor choice; this test set is not a pristine external holdout.
