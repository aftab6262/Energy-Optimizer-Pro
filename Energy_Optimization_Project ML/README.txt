1. Project Objective:
To design a predictive analytical system that forecasts hotel customer demand (occupancy) and calculates the optimized energy consumption (heating/cooling loads) based on the predicted number of guests.

2. Tools and Technologies Used:
- Programming Language: Python 3.12
- Machine Learning Models: Random Forest Regressor (Scikit-Learn)
- Data Manipulation: Pandas, NumPy
- Web Framework (UI): Streamlit
- Model Serialization: Joblib

3. Installation Steps:
Step 1: Install Python on your system.
Step 2: Open the terminal in the project folder.
Step 3: Run the following command to install all dependencies:
pip install -r requirements.txt

4. Execution Command:
To launch the Streamlit prototype, run the following command in the terminal:
streamlit run app.py

5. Description of Inputs and Outputs:
Inputs:
- Hotel Data: Arrival Month, Lead Time (Days).
- Building Physics Data: Compactness, Surface Area, Wall Area, Roof Area.
Outputs:
- Predicted Hotel Occupancy (Number of expected guests).
- Base Energy Load (Empty building energy requirement in kWh).
- Occupancy Adjusted Load (Final optimized energy consumption based on guest count).