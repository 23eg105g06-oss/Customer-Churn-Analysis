import os

from flask import Flask, render_template_string, request
import joblib
import pandas as pd

app = Flask(__name__)

MODEL_PATH = os.path.join('model', 'churn_pipeline.joblib')
DATA_PATH = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'

model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)

CATEGORICAL_OPTIONS = {
    'gender': ['Female', 'Male'],
    'SeniorCitizen': ['0', '1'],
    'Partner': ['Yes', 'No'],
    'Dependents': ['Yes', 'No'],
    'PhoneService': ['Yes', 'No'],
    'MultipleLines': ['No phone service', 'No', 'Yes'],
    'InternetService': ['DSL', 'Fiber optic', 'No'],
    'OnlineSecurity': ['No', 'No internet service', 'Yes'],
    'OnlineBackup': ['No', 'No internet service', 'Yes'],
    'DeviceProtection': ['No', 'No internet service', 'Yes'],
    'TechSupport': ['No', 'No internet service', 'Yes'],
    'StreamingTV': ['No', 'No internet service', 'Yes'],
    'StreamingMovies': ['No', 'No internet service', 'Yes'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['Yes', 'No'],
    'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
}

NUMERIC_FIELDS = ['tenure', 'MonthlyCharges', 'TotalCharges']

FORM_HTML = '''
<!doctype html>
<html lang="en">
  <head>
    <title>Customer Churn Prediction</title>
    <style>
      body { font-family: Arial, sans-serif; padding: 2rem; }
      .section { margin-bottom: 1.5rem; }
      label { display: block; margin-top: 0.5rem; }
      input, select { width: 14rem; padding: 0.3rem; }
    </style>
  </head>
  <body>
    <h1>Customer Churn Predictor</h1>
    <p>Enter customer details and predict churn probability.</p>
    {% if not model_ready %}
      <div style="background:#fffbe0;border:1px solid #ffc; padding:1rem; margin-bottom:1rem;">
        <strong>Model not loaded:</strong> run `python preprocess.py` first to train and save `model/churn_pipeline.joblib`.
      </div>
    {% endif %}
    <form method="post" action="/predict">
      <div class="section">
        <label>Mode</label>
        <select name="mode">
          <option value="custom">Custom input</option>
          <option value="sample">Sample row from CSV</option>
        </select>
      </div>

      <div id="custom-input">
        {% for col, opts in categorical.items() %}
          <label>{{ col }}</label>
          <select name="{{ col }}">
            {% for o in opts %}
              <option value="{{ o }}">{{ o }}</option>
            {% endfor %}
          </select>
        {% endfor %}

        {% for col in numeric %}
          <label>{{ col }}</label>
          <input type="number" name="{{ col }}" step="any" required value="{{ default_numeric[col] }}" />
        {% endfor %}
      </div>

      <div class="section">
        <label>For Sample mode choose row index (0-based)</label>
        <input type="number" name="sample_index" min="0" value="0" />
      </div>

      <button type="submit">Predict</button>
    </form>

    {% if result is defined %}
      <hr>
      <h2>Prediction</h2>
      <p><strong>Churn probability:</strong> {{ result.probability }}</p>
      <p><strong>Predicted class:</strong> {{ result.label }}</p>
      <p><strong>Details:</strong> {{ result.details }}</p>
    {% endif %}
  </body>
</html>
'''


@app.route('/', methods=['GET'])
def home():
    default_numeric = {'tenure': 12, 'MonthlyCharges': 70.0, 'TotalCharges': 700.0}
    model_ready = model is not None
    return render_template_string(
        FORM_HTML,
        categorical=CATEGORICAL_OPTIONS,
        numeric=NUMERIC_FIELDS,
        default_numeric=default_numeric,
        model_ready=model_ready,
    )


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return 'Model not loaded. Run preprocess.py to generate model/churn_pipeline.joblib, then restart app.', 500

    mode = request.form.get('mode', 'custom')

    if mode == 'sample':
        idx = int(request.form.get('sample_index', 0))
        sample_df = pd.read_csv(DATA_PATH)
        if idx < 0 or idx >= len(sample_df):
            msg = f'Index {idx} out of bounds. Dataset has {len(sample_df)} rows.'
            return msg, 400
        input_df = sample_df.loc[[idx]].drop(columns=['customerID', 'Churn'], errors='ignore')
        details = f'Loaded sample row {idx} from dataset.'
    else:
        data = {}
        for col in CATEGORICAL_OPTIONS.keys():
            data[col] = [request.form.get(col)]

        for col in NUMERIC_FIELDS:
            try:
                data[col] = [float(request.form.get(col))]
            except (TypeError, ValueError):
                return f'Invalid value for {col}', 400

        input_df = pd.DataFrame(data)
        details = 'Custom input values.'

    prediction = model.predict(input_df)[0]
    probability = None
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(input_df)[0][1]

    result = {
        'label': 'Churn' if prediction == 1 else 'No churn',
        'probability': f'{probability:.4f}' if probability is not None else 'N/A',
        'details': details
    }

    default_numeric = {'tenure': 12, 'MonthlyCharges': 70.0, 'TotalCharges': 700.0}
    return render_template_string(FORM_HTML, categorical=CATEGORICAL_OPTIONS, numeric=NUMERIC_FIELDS, default_numeric=default_numeric, result=result)


if __name__ == '__main__':
    app.run(debug=True, port=5000)
