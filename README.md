# Titanic Survival Predictor (Streamlit)

Interactive app that wraps the Decision Tree from Project 4. Choose ticket class, sex, age and fare, then press **Predict** to see the estimated chance of survival.

- Model: DecisionTreeClassifier (max_depth=4), about 80% test accuracy
- Data: seaborn `titanic` dataset (714 passengers with known age)
- Educational example, not advice. No personal data is collected.

## Run locally
```
pip install -r requirements.txt seaborn
python train_model.py      # creates model.joblib
streamlit run app.py
```
