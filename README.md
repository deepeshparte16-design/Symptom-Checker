# Disease Prediction Website (Educational ML Demo)

A beginner-friendly Flask website. A user types symptoms separated by commas and the website displays a possible condition predicted by a small Random Forest machine-learning model.

## Important medical notice
This is a classroom/demo project only. The dataset is tiny, illustrative, and not clinically validated. The result is not a diagnosis and must not be used to make healthcare decisions. Symptoms overlap across many conditions. Consult a qualified healthcare professional. For severe or rapidly worsening symptoms, seek urgent medical care.

## Requirements
- Python 3.9 or newer
- VS Code (recommended)

## Run on macOS / Windows

1. Extract the ZIP and open the `disease_prediction_website` folder in VS Code.
2. Open the VS Code terminal.
3. Create and activate a virtual environment:

macOS:
```bash
python3 -m venv venv
source venv/bin/activate
```

Windows:
```bash
python -m venv venv
venv\\Scripts\\activate
```

4. Install packages:
```bash
pip install -r requirements.txt
```

5. Train the ML model (run this once, and again whenever you change the dataset):
```bash
python train_model.py
```

6. Start the website:
```bash
python app.py
```

7. Open this address in your browser:
`http://127.0.0.1:5000`

## How the ML part works
- `symptom_dataset.csv` contains example symptom combinations and labels.
- `train_model.py` converts symptom lists into numeric features using `MultiLabelBinarizer`.
- A `RandomForestClassifier` learns patterns from those examples.
- `app.py` converts the user's typed symptoms into the same feature format and asks the trained model for a prediction.

## Supported symptom keywords
Use underscores for multi-word symptoms. Example:
`fever, cough, body_ache`

Supported keywords are listed in the website below the form. This model only recognises those exact keywords.
