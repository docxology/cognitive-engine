# Neural Network Test Report

Generated on: 2026-12-12 09:15:32

## Test Summary
- Total Tests: 8
- Passed: 1
- Failed: 7
- Average Inference Time: 0.000035s

## Performance Profile
- Mean MSE: 0.044421
- Median Inference Time: 0.000026s
- 95th Percentile Time: 0.000072s

## Context Analysis
- unknown: 0 tests
- command_test: 1 tests
- complex_query_test: 2 tests
- greeting_test: 1 tests
- question_test: 3 tests

## Confidence Statistics
- Mean Confidence: 0.00
- Std Deviation: 0.00
- Range: [0.00, 0.00]

## Network Architecture
- Total Parameters: 238,016
- Layer Count: 5
- Device: cpu
- Optimizer: adam

## Test Details
### greeting_test
- Passed: False
- MSE: 0.040185
- Inference Time: 0.000090s
- Context: greeting_test
- Confidence: 0.00
- Error: Unknown error

### question_test
- Passed: False
- MSE: 0.051288
- Inference Time: 0.000034s
- Context: question_test
- Confidence: 0.00
- Error: Unknown error

### command_test
- Passed: False
- MSE: 0.040049
- Inference Time: 0.000026s
- Context: command_test
- Confidence: 0.00
- Error: Unknown error

### complex_query_test
- Passed: False
- MSE: 0.041141
- Inference Time: 0.000025s
- Context: complex_query_test
- Confidence: 0.00
- Error: Unknown error

### emotion_test
- Passed: False
- MSE: 0.038259
- Inference Time: 0.000023s
- Context: complex_query_test
- Confidence: 0.00
- Error: Unknown error

### location_test
- Passed: False
- MSE: 0.048958
- Inference Time: 0.000022s
- Context: question_test
- Confidence: 0.00
- Error: Unknown error

### recommendation_test
- Passed: False
- MSE: 0.051072
- Inference Time: 0.000021s
- Context: question_test
- Confidence: 0.00
- Error: Unknown error

### error_handling_test
- Passed: True
- MSE: 1.000000
- Inference Time: 0.000037s

## Generated Visualizations
- interactive_dashboard: visualizations/interactive_dashboard.html
