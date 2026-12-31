# Food Delivery Time Prediction System Using Machine Learning

## 1. Project Overview

This project uses supervised machine learning regression algorithms to estimate food delivery duration from historical food-delivery records. It explores how delivery distance, road traffic, weather conditions, delivery-partner ratings and other available information relate to delivery time.

The project includes data cleaning, exploratory data analysis (EDA), model training, model evaluation, model comparison and feature-importance visualization. The notebook was executed using **Google Colab**.

## 2. Project Objectives

- Understand and prepare a real-world food-delivery dataset.
- Explore patterns and relationships in the dataset using charts.
- Predict delivery duration using regression algorithms.
- Compare Linear Regression, Decision Tree Regression and Random Forest Regression.
- Evaluate the models using MAE, RMSE and R².
- Identify influential input features using feature importance.

## 3. Dataset

- **Dataset name:** Zomato Delivery Operations dataset
- **Dataset page:** https://huggingface.co/datasets/Samruddhi-Desai/zomato_delivery_EDA
- **Original source credited by the dataset card:** Kaggle, `saurabhbadole/zomato-delivery-operations-analytics-dataset`
- **File used:** `zomato_cleaned.csv`
- **Published cleaned version described by the dataset card:** 38,964 rows and 22 columns
- **Target column:** `Time_taken (min)`
- **Problem type:** Supervised learning – regression

The dataset contains fields such as delivery-partner age and ratings, delivery distance, weather conditions, road-traffic density, vehicle condition, vehicle type, multiple deliveries, festival information and city category.

The available dataset does not contain direct food-preparation time, courier experience in years or live traffic/weather feeds. The project does not claim to use those variables.

**Dataset attribution:** The Hugging Face dataset page currently identifies the dataset license as MIT and credits the Kaggle source above. The dataset file is included in this repository for the course submission. Please retain the source attribution and check the dataset page and upstream source terms when redistributing the data.

## 4. Tools and Technologies

- **Programming language:** Python
- **Environment used for project execution:** Google Colab
- **Notebook format:** Jupyter Notebook (`.ipynb`)
- **Libraries:** NumPy, Pandas, Matplotlib, Seaborn
- **Machine-learning library:** Scikit-learn
- **Algorithms:** Linear Regression, Decision Tree Regression, Random Forest Regression
- **Other tools:** Git and GitHub for version control and submission; VS Code may be used to organize or edit files

## 5. Project Workflow

1. Load the external CSV dataset.
2. Inspect the data types, columns and missing values.
3. Clean and preprocess the available data.
4. Perform exploratory data analysis and generate visualizations.
5. Separate input features and the target delivery-time column.
6. Split the data into training and testing sets.
7. Train the three regression algorithms.
8. Evaluate each model using MAE, RMSE and R².
9. Compare the model results and inspect feature importance.
10. Summarize the findings and limitations.

## 6. Model Performance Results

The following values are from the project's executed Google Colab run and its `outputs/model_comparison.csv` file.

| Regression model | MAE (minutes) | RMSE (minutes) | R² score |
|---|---:|---:|---:|
| Random Forest Regression | **3.083554** | **3.871120** | **0.823919** |
| Decision Tree Regression | 3.220163 | 4.083746 | 0.804045 |
| Linear Regression | 4.693484 | 5.901220 | 0.590812 |

Random Forest Regression achieved the lowest MAE and RMSE and the highest R² score among the three models in this run. Its MAE indicates an average absolute prediction error of approximately 3.08 minutes on the test data. The R² score indicates that the model explains approximately 82.4% of the variation in the test-set target values.

- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** gives greater penalty to larger prediction errors; lower is better.
- **R²:** indicates the proportion of variation explained by the model; a value closer to 1 is generally better.

## 7. Feature Importance

The generated feature-importance chart ranks variables used by the selected tree-based model. In this run, delivery-partner ratings, delivery distance, low road-traffic-density category, multiple deliveries and delivery-partner age appear among the leading features.

Feature importance describes how the fitted model uses the input variables. It does not prove that a feature causes a change in delivery time.

## 8. Repository Structure

```text
smart-food-delivery-time-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                         # Optional local demonstration
├── download_dataset.py             # Dataset download helper
├── train_model.py                  # Model training and evaluation
├── PROJECT_REPORT_TEMPLATE.md
├── LICENSE_DATASET_NOTE.md
├── data/
│   ├── zomato_cleaned.csv           # External dataset used
│   └── README.md
├── notebooks/
│   └── Food_Delivery_Time_Prediction.ipynb
├── src/
│   ├── __init__.py
│   └── pipeline_utils.py
├── tests/
│   └── test_pipeline_utils.py
├── outputs/
│   ├── model_comparison.csv
│   ├── test_predictions.csv
│   └── generated PNG charts
└── models/                          # Model files may be generated when training
```

## 9. How to Open and Run the Project in Google Colab

The project notebook is intended to be run in Google Colab. The supporting Python files and dataset are stored in this GitHub repository and are cloned into the Colab runtime by the notebook setup cell.

1. Open this GitHub repository and copy its HTTPS URL.
2. Open `notebooks/Food_Delivery_Time_Prediction.ipynb` in Google Colab using the repository's **Open in Colab** link or Colab's **File → Open notebook → GitHub** option.
3. In the notebook's first setup cell, replace `YOUR-USERNAME` with the GitHub account name that owns the repository. Confirm that the repository name in the URL matches this repository.
4. Run the setup cell. It clones the repository into `/content/`, sets the project folder as the working directory, and checks that `data/zomato_cleaned.csv` exists.
5. Install the runtime libraries (Jupyter and Notebook do not need to be reinstalled in Colab):

   ```python
   !pip install -q numpy pandas matplotlib seaborn scikit-learn joblib
   ```

6. Run the remaining notebook cells from top to bottom using **Runtime → Run all**.
7. The training step writes the model-comparison table and visualizations to the `outputs/` folder.

**Note:** Colab runtimes are temporary. Each time a fresh runtime starts, run the setup cell again so the repository files and dataset are cloned into that runtime. Save or download the executed notebook and generated outputs when you need to preserve them.

## 10. Project Visualizations

The following charts are generated by the notebook and stored in `outputs/`:

### Actual vs Predicted Delivery Time

![Actual vs Predicted Delivery Time](outputs/actual_vs_predicted.png)

### Model Comparison

![Model Comparison](outputs/model_comparison.png)

### Feature Importance

![Feature Importance](outputs/feature_importance.png)

## 11. Optional Local Demonstration

`app.py` provides an optional Streamlit interface for a local demonstration. Hosting or deployment is not required for this project submission.

## 12. Limitations

- Predictions depend on the historical dataset and its available columns.
- The project does not receive live traffic or weather information.
- Food preparation time and courier experience in years are not available as direct input columns in this dataset.
- Model performance on other cities, time periods or delivery services may differ.
- Feature importance and correlations should not be interpreted as proof of cause and effect.

## 13. Conclusion

This project demonstrates how data science methods and supervised machine learning regression algorithms can be applied to a food-delivery time estimation problem. The dataset was inspected and prepared, exploratory analysis was performed, and three regression models were trained and evaluated. In the recorded experiment, Random Forest Regression achieved the strongest results among the tested models. The work provided practical experience in data preprocessing, visualization, regression modelling, model evaluation and interpretation.

## 14. References

- Dataset: https://huggingface.co/datasets/Samruddhi-Desai/zomato_delivery_EDA
- Scikit-learn: https://scikit-learn.org/stable/
- Pandas: https://pandas.pydata.org/docs/
- Google Colab FAQ: https://research.google.com/colaboratory/faq.html
