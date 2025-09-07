# Bangalore Home Price Prediction

## Overview

This project predicts Bangalore home prices using machine learning models and provides a web interface for user interaction. The project consists of:

* **Model scripts**: Python scripts to train and handle machine learning models.
* **Client**: Frontend files (`HTML`, `CSS`, `JS`) for user interaction.
* **Server**: Backend server using Python to serve predictions.
* **Data & Artifacts**: CSV dataset, model pickle files, and necessary JSON files.

## Project Structure

```
banglore_home_price/
├── client/             # Frontend files
│   ├── app.html
│   ├── app.css
│   └── app.js
├── model/              # ML model scripts and data
│   ├── banglore_home_price.py
│   ├── bangaluru_house_prices.csv
│   ├── banglore_home_prices_model.pickle
│   └── columns.json
├── server/             # Backend server and utilities
│   ├── server.py
│   ├── util.py
│   └── artifacts/      # Saved models and columns.json
└── person_classfier_model.py  # Additional model script
```

## Requirements

* Python 3.10+
* Flask
* Pandas
* NumPy
* scikit-learn

## Setup Instructions

1. **Clone the repository**

```bash
git clone <repo_url>
cd banglore_home_price
```

2. **Create virtual environment and install dependencies**

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

3. **Run the server**

```bash
python server/server.py
```

4. **Access the web app**
   Open `client/app.html` in your browser or access via the server if configured.

## Notes

* Ensure the `artifacts` folder contains the correct trained model and `columns.json`.
* The frontend communicates with the server via API endpoints defined in `server.py`.

## Author

Pawan Gupta
