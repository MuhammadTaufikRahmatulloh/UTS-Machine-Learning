import joblib
import pandas as pd
import sys

MODEL_PATH = 'rf_hotel_is_canceled.joblib'

def inspect_model(path=MODEL_PATH):
    try:
        obj = joblib.load(path)
    except Exception as e:
        print('Failed to load model:', e)
        sys.exit(1)

    print('Loaded object type:', type(obj))
    if isinstance(obj, dict):
        print('Keys:', list(obj.keys()))
        for k, v in obj.items():
            print(k, '->', type(v), 'has_predict?', hasattr(v, 'predict'))
        # attempt to extract an estimator
        model = None
        for k in ('model','clf','estimator','classifier','pipeline','random_forest'):
            if k in obj and hasattr(obj[k], 'predict'):
                model = obj[k]
                print('Using key:', k)
                break
        if model is None:
            for v in obj.values():
                if hasattr(v, 'predict'):
                    model = v
                    print('Using first value with predict')
                    break
    else:
        model = obj
        print('Has predict?', hasattr(model, 'predict'))

    if not hasattr(model, 'predict'):
        print('No estimator with predict found in the joblib file.')
        sys.exit(2)

    # Build a minimal DataFrame to test prediction
    # NOTE: adjust columns to match your model's expected features if necessary
    sample = pd.DataFrame([{
        'lead_time': 30,
        'stays_in_weekend_nights': 0,
        'stays_in_week_nights': 2,
        'adults': 2,
        'children': 0,
        'meal': 'BB'
    }])

    # one-hot encode like in app
    sample = pd.get_dummies(sample)

    # try to align columns if the model exposes feature_names_in_
    try:
        feature_names = model.feature_names_in_
        for c in feature_names:
            if c not in sample.columns:
                sample[c] = 0
        sample = sample[feature_names]
    except Exception:
        pass

    # run predict
    try:
        pred = model.predict(sample)
        print('Prediction result:', pred)
    except Exception as e:
        print('Predict failed:', e)
        sys.exit(3)

if __name__ == '__main__':
    inspect_model()
