# Employee Compensation Prediction Using Gradient Descent

**Author:** Kevin Cauley

## Executive Research Summary

This research investigated the application of batch gradient descent to multiple linear regression for employee compensation prediction. The analysis utilized 1,000 synthetic employee observations and examined the influence of feature standardization, learning rate selection, theoretical optimization, and early stopping on computational and predictive performance.

## Research Methodology

The dataset was partitioned into 800 training and 200 testing observations. The regression model utilized tenure, occupation, and work arrangement as predictors. Training-derived standardization parameters were applied to both partitions. Ordinary least squares provided a numerical and predictive reference benchmark.

## Computational Optimization Findings

The original gradient descent implementation executed 5 000 iterations, whereas the theoretically optimized configuration executed 27 iterations. This represented a 99.46% reduction in executed iterations.

Median optimization runtime decreased from 288.44 milliseconds to 1.67 milliseconds, corresponding to a 172.9-fold observed runtime speedup. These measurements exclude optimization setup costs and are specific to the benchmark environment.

## Predictive Performance

The optimized gradient descent model achieved a testing RMSE of $14,670.09, a testing MAE of $11,647.25, and a testing R-squared of 0.8541. The model reduced testing RMSE by 61.81% relative to the mean salary benchmark.

Compared with ordinary least squares, the optimized configuration produced an additional testing RMSE of $28.08, representing a relative difference of 0.1918%.

## Preliminary Generalizability

The optimized model achieved a training RMSE of $14,181.62 and a testing RMSE of $14,670.09. The relative RMSE gap of 3.44% suggests comparable performance across the established partitions, although external generalizability remains unestablished.

The mean testing residual was $1,261.17. Residuals were defined as actual compensation minus predicted compensation; positive mean residuals indicate average underprediction.

## Research Hypothesis Evaluation

4 of 4 evaluation hypotheses satisfied their established descriptive research criteria. These findings do not constitute formal statistical significance or population-level equivalence.

## Practical HR Implications

The methodology demonstrates potential applications in exploratory compensation benchmarking, workforce planning, compensation budgeting, and salary anomaly investigation. Operational implementation would require representative data, uncertainty assessment, fairness evaluation, and appropriate human oversight.

## Research Limitations

- Synthetic Data: The dataset represents synthetic employee observations rather than verified organizational compensation records.
- Sample Size: The analysis was conducted using 1,000 observations, limiting conclusions regarding computational scalability.
- Single Data Partition: Predictive evaluation utilized one 80/20 training/testing partition rather than repeated resampling.
- Exploratory Feature Assessment: Exploratory feature assessment preceded partitioning and may have indirectly informed model specification.
- Linear Model Specification: The regression model assumes an additive linear relationship between encoded predictors and compensation.
- OLS-Dependent Early Stopping: The early stopping threshold depends on the training OLS objective and is not a validation-based regularization procedure.
- Runtime Benchmarking Scope: Runtime measurements are environment-specific and exclude OLS benchmark calculation and theoretical learning rate derivation.
- Descriptive Hypothesis Evaluation: Research hypotheses were evaluated using descriptive numerical thresholds rather than formal statistical equivalence tests.
- Compensation Fairness: Occupational residual analysis does not establish demographic fairness or compensation equity.
- Predictive Uncertainty: Point predictions were evaluated without constructing individual prediction intervals.

## Future Research

- External Validation: Evaluate predictive performance using representative organizational compensation data.
- Repeated Resampling: Conduct repeated cross-validation with feature assessment and preprocessing contained within training folds.
- Alternative Optimization Algorithms: Compare batch gradient descent with stochastic gradient descent, mini-batch gradient descent, momentum, and adaptive optimization methods.
- Scalability Assessment: Investigate computational efficiency across increasing sample sizes and predictor dimensionality, including optimization setup costs.
- Alternative Model Specifications: Evaluate interaction effects, nonlinear relationships, and regularized regression models.
- Predictive Uncertainty: Develop and assess prediction intervals and uncertainty quantification procedures.
- Responsible Compensation Analytics: Investigate subgroup performance, compensation fairness, privacy, and governance requirements.

## Final Research Conclusion

The findings demonstrate that theoretical learning rate selection and convergence-based early stopping can substantially reduce iterative computational requirements while maintaining comparable predictive performance within the investigated synthetic dataset. Specifically, a 99.46% reduction in executed iterations was achieved with a relative testing RMSE difference of 0.1918% compared with ordinary least squares.

The research contributes a reproducible demonstration of the relationship between optimization geometry, numerical convergence, computational efficiency, and predictive performance. The findings should be interpreted as methodological evidence rather than validated organizational compensation recommendations.
