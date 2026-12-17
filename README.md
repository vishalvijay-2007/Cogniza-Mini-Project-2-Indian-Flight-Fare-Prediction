# ✈️ Indian Flight Fare Analysis and Prediction

## 📌 Project Overview

Indian Flight Fare Analysis and Prediction is a Machine Learning project that analyzes flight booking data and predicts flight ticket prices based on different travel-related features.

The project uses historical Indian flight fare data to understand pricing patterns and build a predictive model using Random Forest Regression.

## 🎯 Project Objectives

- Analyze Indian flight fare datasets.
- Understand fare variations across airlines and routes.
- Perform data cleaning and preprocessing.
- Visualize flight fare patterns using graphs.
- Build a Machine Learning model to predict ticket prices.
- Evaluate model performance using regression metrics.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## 📂 Project Structure

```text
Indian_Flight_Fare_Analysis_and_Prediction/
│
├── data/
│   ├── Data_Train.xlsx
│   ├── Test_set.xlsx
│   └── Sample_submission.xlsx
│
├── notebooks/
│   └── Indian_Flight_Fare_Analysis_and_Prediction.ipynb
│
├── models/
│   └── flight_fare_model.pkl
│
├── src/
│   ├── train_model.py
│   ├── flight_fare_utils.py
│   └── predict.py
│
├── flight_fare_predictions.csv
├── requirements.txt
└── README.md
```

## 📊 Dataset Information

The project uses Indian flight fare datasets containing information about:

- Airline
- Source and destination
- Journey date
- Departure and arrival time
- Duration
- Total stops
- Ticket price

Training dataset: 10,683 records  
Testing dataset: 2,671 records

## ⚙️ Machine Learning Model

**Algorithm:** Random Forest Regressor

The model uses a preprocessing pipeline with One-Hot Encoding to convert categorical features into numerical values.

### Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 592.99 |
| RMSE | 1472.55 |
| R² Score | 0.896 |

The model achieved an R² score of 0.896 (89.6%) on the validation dataset.

## 📈 Data Visualization

The project includes visualizations for:

- Flight fare distribution
- Average fare by airline
- Average fare by source
- Average fare by destination
- Fare comparison based on stops
- Actual vs Predicted flight fares

## 🚀 Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/vishalvijay-2007/Cogniza-Mini-Project-2-Indian-Flight-Fare-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd Cogniza-Mini-Project-2-Indian-Flight-Fare-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks` folder to explore the analysis and model development.

## 📁 Project Output

- Trained Machine Learning model: `flight_fare_model.pkl`
- Flight fare predictions: `flight_fare_predictions.csv`
- Data analysis and visualizations: Jupyter Notebook

## 👨‍💻 Author

**Vishal Vijay**

B.Tech Artificial Intelligence and Machine Learning Student

GitHub: https://github.com/vishalvijay-2007

## 📜 License

This project is created for educational and internship purposes.

---

⭐ If you find this project useful, feel free to explore the repository!
