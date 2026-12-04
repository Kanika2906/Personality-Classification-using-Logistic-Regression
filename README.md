# 🧠 Personality Classification using Logistic Regression

## 📌 Project Overview

This project focuses on building a **Machine Learning classification model** using Logistic Regression to predict personality types based on individual behavioral patterns.

The model classifies individuals into two categories:
- **Introvert**
- **Ambivert**
- **Extrovert**

A synthetic dataset is used to train the model based on features such as social activity level, communication frequency, time spent alone, and personal interests.

The project demonstrates the complete Machine Learning workflow, from data generation and preprocessing to model training, evaluation, and prediction.

## 🎯 Project Objectives

- Understand binary classification using Logistic Regression.
- Generate and handle synthetic datasets.
- Perform data cleaning and preprocessing.
- Select relevant features for model training.
- Train and test a Logistic Regression model.
- Evaluate model performance using classification metrics.
- Predict personality types based on behavioral features.

## 🛠️ Technologies & Libraries Used

- **Python** – Programming language
- **NumPy** – Numerical operations and array handling
- **Pandas** – Data manipulation and analysis
- **Scikit-learn** – Machine Learning model building and evaluation

## 📊 Dataset Description

The project uses a synthetically generated dataset containing behavioral features that help classify personality types.

| Feature | Description |
|---|---|
| Social Activity Level | Measures how frequently a person participates in social activities |
| Communication Frequency | Indicates how often a person communicates with others |
| Time Spent Alone | Represents the amount of time spent alone |
| Interests | Represents personal interests and activity preferences |
| Personality Type | Target variable (Introvert / Extrovert) |

**Note:** The dataset is synthetic and created for educational purposes. It does not represent scientifically validated personality assessments.

## ⚙️ Project Workflow

1. **Data Generation:** Create a synthetic dataset containing behavioral information.
2. **Data Exploration:** Understand the dataset using Pandas and NumPy.
3. **Data Preprocessing:** Handle missing values, encode categorical variables, and prepare features.
4. **Feature Selection:** Select relevant input features for classification.
5. **Model Training:** Train a Logistic Regression model using Scikit-learn.
6. **Model Evaluation:** Evaluate the model using accuracy, precision, recall, and confusion matrix.
7. **Prediction:** Use the trained model to predict personality types for new input data.

## 🤖 Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised Machine Learning algorithm used for classification problems.

It predicts the probability of an observation belonging to a particular class.

In this project, Logistic Regression is used for **binary classification**, where the output is either Introvert or Extrovert.

## 📈 Model Evaluation Metrics

The model performance is evaluated using:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted positive cases are actually positive.
- **Recall:** Measures how many actual positive cases are correctly identified.
- **Confusion Matrix:** Shows correct and incorrect predictions made by the model.

## 💡 Key Learnings

Through this project, I learned:

- How to generate and work with synthetic datasets.
- Data cleaning and preprocessing techniques.
- Feature selection for Machine Learning.
- Implementation of Logistic Regression.
- Training and testing classification models.
- Evaluating models using different performance metrics.
- Making predictions using a trained ML model.

## 📁 Project Structure

```text
Personality-Classification/
│
├── Personality_Classification.ipynb
├── README.md
└── requirements.txt
```

## 🚀 How to Run the Project

**1. Clone the repository**

```bash
git clone YOUR_REPOSITORY_LINK
```

**2. Navigate to the project folder**

```bash
cd Personality-Classification
```

**3. Install the required libraries**

```bash
pip install numpy pandas scikit-learn jupyter
```

**4. Run Jupyter Notebook**

```bash
jupyter notebook
```

**5. Open the notebook**

Open `Personality_Classification.ipynb` and execute the cells to explore the complete workflow.

## 👩‍💻 Author

**Kanika Banga**

B.Tech Computer Science Engineering

Interested in Data Analytics, Machine Learning, and Data Science.

---

⭐ If you find this project useful, consider giving this repository a star!
