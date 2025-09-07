import pickle
import pandas as pd
import json
import numpy as np

__locations = None
__data_columns = None
__model = None

def load_saved_artifacts():
    print("loading saved artifacts...start")
    global  __data_columns
    global __locations

    with open("./artifacts/columns.json", "r") as f:
        __data_columns = json.load(f)['data_columns']
        __locations = __data_columns[3:]  # first 3 columns are sqft, bath, bhk

    global __model
    if __model is None:
        with open('./artifacts/banglore_home_prices_model.pickle', 'rb') as f:
            __model = pickle.load(f)
    print("loading saved artifacts...done")

def get_location_names():
    return __locations

def get_data_columns():
    return __data_columns
def get_estimated_price(location,sqft,bhk,bath):
    cols = list(__model.feature_names_in_)
    x = pd.DataFrame(np.zeros((1, len(cols))), columns=cols)

    # Fill numeric features
    x.iloc[0, 0] = sqft  # total_sqft
    x.iloc[0, 1] = bath
    x.iloc[0, 2] = bhk

    # Handle location (case-insensitive)
    loc_map = {c.lower(): c for c in cols}
    loc = location.lower()
    if loc in loc_map:
        x.loc[0, loc_map[loc]] = 1

    return round(__model.predict(x)[0], 2)

if __name__ == '__main__':
    load_saved_artifacts()
    print(get_location_names())
    print(get_estimated_price('1st Phase JP Nagar', 1000, 3, 3))
    print(get_estimated_price('1st Phase JP Nagar', 1000, 2, 2))
    print(get_estimated_price('Kalhalli', 1000, 2, 2))  # other location
    print(get_estimated_price('Ejipura', 1000, 2, 2))  # other location


