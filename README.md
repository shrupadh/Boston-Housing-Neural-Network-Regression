# Boston-Housing-Neural-Network-Regression
Neural network regression on the Boston Housing dataset using Keras, 4-fold cross-validation, early stopping, and L2 regularization.

This project applies **feedforward neural network regression using TensorFlow/Keras** to the Boston Housing dataset. The goal is to predict median home values from neighborhood characteristics and compare different neural network architectures using cross-validation.

## Dataset

The Boston Housing dataset contains **506 observations** and **13 numerical predictor variables**.

- Training set: 404 observations
- Test set: 102 observations
- Response variable: Median home value (MEDV)
- Response values are expressed in thousands of dollars

The predictor variables were standardized before neural network training because they are measured on different numerical scales.

## Neural Network Models

Four neural network architectures were evaluated using **4-fold cross-validation** and Mean Absolute Error (MAE).

| Model | Architecture | L2 Regularization | Validation MAE |
|---|---|---|---:|
| **Model A** | 64 → 64 | No | **2.3629** |
| Model B | 128 | No | 2.4514 |
| Model C | 64 → 64 | 0.01 | 2.4911 |
| Model D | 128 | 0.01 | 2.4978 |

The models used **ReLU activation**, the **RMSprop optimizer**, MSE loss, and a batch size of 16.

Model A was initially trained for 200 epochs. Based on the 4-fold cross-validation results, **59 epochs** were selected as the training duration for model comparison.

## Model Comparison

Model A, containing **two hidden layers with 64 units each**, achieved the lowest validation MAE and was selected as the final model.

Adding L2 regularization did not improve validation performance for either neural network architecture in this analysis.

![Model Comparison](Figures/model_comparison_mae.png)

## Cross-Validation Performance

The validation MAE was monitored across training epochs to determine an appropriate training duration.

![Validation MAE](Figures/model_a_validation_mae.png)

## Final Model Performance

The selected Model A was trained using the complete training dataset and evaluated on the previously unseen test set.

**Final Test MAE: 2.8752**

Since home values are measured in thousands of dollars, this represents an average absolute prediction error of approximately **$2,875**.

### Actual vs. Predicted Values

![Actual vs Predicted](Figures/actual_vs_predicted.png)

Most predictions followed the overall relationship between actual and predicted home values, although some observations showed larger prediction errors.

## Tools and Libraries

- Python
- Jupyter Notebook
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- Matplotlib

## Conclusion

The **two-hidden-layer neural network with 64 units per layer and no L2 regularization** achieved the best cross-validation performance. The project demonstrates the use of feature standardization, 4-fold cross-validation, epoch selection, L2 regularization, and model comparison for neural network regression.
After model selection, Model A was trained using the complete training dataset and evaluated on the previously unseen test set. The final model achieved a **test MAE of 2.8752**, corresponding to an average absolute prediction error of approximately **$2,875**.

Overall, this analysis demonstrates the importance of **feature standardization, cross-validation, training-duration selection, regularization, and model comparison** when developing neural network regression models.
