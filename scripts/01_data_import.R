# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 01_data_import.R
# Purpose: Import and assess the synthetic HR dataset
# ============================================================

# 1. Load Libraries ------------------------------------------------

library(readxl)
library(tidyverse)

# 2. Import Data ---------------------------------------------------

hr_data <- read_excel("data/HR_Data.xlsx")

# 3. Inspect Data --------------------------------------------------

# Dataset dimensions
dim(hr_data)

# Variable names
names(hr_data)

# Data structure and types
glimpse(hr_data)

# Descriptive statistics
summary(hr_data)

# Missing values by variable
colSums(is.na(hr_data))

# Duplicate records
sum(duplicated(hr_data))

# 4. Analysis and Discussion of Results -----------------------
#
# This project utilizes a subset of the synthetic HR dataset
# developed for my 2025 Master's Research Project (MRP) at
# Saint Louis University. The original dataset was constructed
# using publicly available labor statistics and organizational
# research to simulate workforce dynamics in the IT industry.
#
# For this project, the analysis focuses on employee compensation
# and the application of batch gradient descent as a method for
# optimizing a multiple linear regression model.
#
# The dataset consists of 1,000 unique employee records and
# 14 variables, including three numerical variables and
# 11 categorical or character-based variables.
#
# An initial assessment of data quality revealed no missing
# values, duplicate records, or blank character values.
# Additionally, all 1,000 employee identifiers were unique.
# As such, no observations were removed or imputed during
# the initial data preparation process.
#
# Employee salaries ranged from $38,711 to $256,358, with a
# mean of $97,278 and a median of $89,643. The difference
# between the mean and median suggests a positively skewed
# distribution, which will be further assessed during
# exploratory data analysis (EDA).


# 5. Limitations ----------------------------------------------
#
# While the synthetic dataset provides an environment for
# statistical learning and experimentation without compromising
# employee privacy, the relationships observed throughout this
# project may reflect the underlying data generation process.
#
# As such, the findings should be interpreted within the
# context of a proof of concept rather than as empirical
# evidence of compensation practices in the IT industry.


# 6. Export Data Quality Results ------------------------------

data_quality <- tibble(
  Variable = names(hr_data),
  Data_Type = sapply(hr_data, function(x) class(x)[1]),
  Missing_Values = colSums(is.na(hr_data)),
  Unique_Values = sapply(hr_data, n_distinct)
)

write_csv(
  data_quality,
  "results/data_quality_summary.csv"
)
