# ============================================================
# Project: Employee Compensation Prediction Using Gradient Descent
# Author: Kevin Cauley
# Script: 01_data_import.R
# Purpose: Import and assess the synthetic HR dataset
# ============================================================

# 1. Load Libraries ------------------------------------------------

library(readxl)
library(tidyverse)

# Shared presentation and export helpers -----------------------------------
dir.create("results", showWarnings = FALSE, recursive = TRUE)
dir.create("figures", showWarnings = FALSE, recursive = TRUE)
project_theme <- theme_minimal(base_size = 12) + theme(
  plot.title = element_text(face = "bold", colour = "#17324F", size = 16),
  plot.subtitle = element_text(colour = "#475569", margin = margin(b = 12)),
  plot.caption = element_text(colour = "#64748B", hjust = 0),
  panel.grid.minor = element_blank(), legend.position = "bottom",
  plot.title.position = "plot", plot.caption.position = "plot",
  plot.background = element_rect(fill = "white", colour = NA))
project_table <- function(data, filename, title, subtitle = NULL) {
  print(data, n = Inf, width = Inf)
  if (requireNamespace("gt", quietly = TRUE)) {
    tab <- gt::gt(data) %>% gt::tab_header(title = title, subtitle = subtitle) %>%
      gt::tab_options(heading.background.color = "#17324F",
                      column_labels.background.color = "#DCEBF0",
                      table.font.size = 13)
    gt::gtsave(tab, file.path("results", paste0(filename, ".html")))
  }
  invisible(data)
}
project_plot <- function(plot, filename) {
  print(plot)
  ggsave(file.path("figures", filename), plot = plot, width = 11,
         height = 6.5, dpi = 300, bg = "white")
}
# Animations are opt-in to avoid rendering GIFs repeatedly during sourcing.
# Run options(hr.animations = TRUE) before sourcing to enable them.
project_animation <- function(data, filename, title, group_label) {
  if (!isTRUE(getOption("hr.animations", FALSE))) return(invisible(NULL))
  if (!requireNamespace("gganimate", quietly = TRUE) ||
      !requireNamespace("gifski", quietly = TRUE)) {
    warning("Install gganimate and gifski to render animations.")
    return(invisible(NULL))
  }
  data <- data %>% filter(is.finite(Cost), Cost > 0) %>%
    arrange(Iteration) %>% mutate(Iteration = as.integer(Iteration))
  p <- ggplot(data, aes(Iteration, Cost, colour = Series, group = Series)) +
    geom_line(linewidth = 1) + scale_y_log10(labels = scales::label_comma()) +
    scale_colour_manual(values = rep(c("#17324F", "#217D87", "#B58A43", "#64748B", "#457B9D", "#9C5260"), length.out = n_distinct(data$Series))) +
    labs(title = title, subtitle = paste0(group_label, " | Iteration: {frame_along}"),
         x = "Iteration", y = "Training MSE (log scale)", colour = NULL) +
    project_theme + gganimate::transition_reveal(Iteration)
  gif <- gganimate::animate(p, nframes = 100, fps = 12, width = 960,
                            height = 600, renderer = gganimate::gifski_renderer())
  gganimate::anim_save(file.path("figures", filename), animation = gif)
}


# 2. Import Data ---------------------------------------------------

stopifnot(file.exists("data/HR_Data.xlsx"))
hr_data <- read_excel("data/HR_Data.xlsx")
required <- c("Employee_ID", "Average_Salary", "Tenure_Years", "Occupation", "Work_Arrangement")
stopifnot(all(required %in% names(hr_data)), nrow(hr_data) > 0,
          is.numeric(hr_data$Average_Salary), is.numeric(hr_data$Tenure_Years))
blank_counts <- vapply(hr_data, function(x) if (is.character(x))
  sum(!is.na(x) & trimws(x) == "") else 0L, integer(1))
stopifnot(!anyNA(hr_data), !anyDuplicated(hr_data),
          !anyDuplicated(hr_data$Employee_ID), all(blank_counts == 0),
          all(is.finite(hr_data$Average_Salary)), all(hr_data$Average_Salary > 0),
          all(is.finite(hr_data$Tenure_Years)), all(hr_data$Tenure_Years >= 0))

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
  Blank_Values = unname(blank_counts),
  Unique_Values = sapply(hr_data, n_distinct)
)

write_csv(
  data_quality,
  "results/data_quality_summary.csv"
)

quality_scorecard <- tibble(Check = c("Records", "Variables", "Missing cells", "Blank cells", "Duplicate rows", "Duplicate IDs"), Value = c(nrow(hr_data), ncol(hr_data), sum(is.na(hr_data)), sum(blank_counts), sum(duplicated(hr_data)), sum(duplicated(hr_data$Employee_ID))))
project_table(quality_scorecard, "data_quality_scorecard", "Data Quality Scorecard", "Synthetic HR dataset")
project_table(data_quality, "data_quality_detail", "Variable-Level Data Quality")
write_csv(quality_scorecard, "results/data_quality_scorecard.csv")
