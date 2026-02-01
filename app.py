# File: app.py
import gradio as gr
import pandas as pd
import pickle
import os

#STEP 1: Load the Model
model_path = os.path.join(os.path.dirname(__file__), "insurance_model.pkl")

try:
    with open(model_path, "rb") as f:
        best_model = pickle.load(f)
    print("Model loaded successfully from insurance_model.pkl")
except FileNotFoundError:
    print(f" Error: {model_path} not found! Ensure you exported the model first.")
    exit()

#STEP 2: Prediction Function
def predict_insurance(age, sex, bmi, children, smoker, region):
    is_parent = 1 if children > 0 else 0
    
    
    input_df = pd.DataFrame(
        [[age, sex, bmi, children, region, smoker, is_parent]], 
        columns=['age', 'sex', 'bmi', 'children', 'region', 'smoker', 'is_parent']
    )
    
    prediction = best_model.predict(input_df)[0]
    return f"Annual Insurance Cost: ${prediction:,.2f}"

#STEP 3: Gradio Interface 
app = gr.Interface(
    fn=predict_insurance,
    inputs=[
        gr.Number(label="Age (Years)", value=25),
        gr.Dropdown(["male", "female"], label="Sex"),
        gr.Slider(10, 50, label="BMI", value=24.5),
        gr.Number(label="Number of Children", value=0),
        gr.Radio(["yes", "no"], label="Smoker?"),
        gr.Dropdown(["northeast", "northwest", "southeast", "southwest"], label="Region")
    ],
    outputs=gr.Textbox(label="Predicted Cost"),
    title="Medical Premium Predictor",
    description="Optimized Random Forest Model for Health Insurance Estimation."
)

if __name__ == "__main__":
    app.launch(share=True, theme="glass")