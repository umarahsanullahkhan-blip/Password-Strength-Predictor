# Password Strength Classifier
Logistic regression on character-count features, with a Flask backend and HTML front end.
Needs Python 3.12 or newer.

    pip install -r requirements.txt
    python app.py              # open http://127.0.0.1:5000
    python test_app.py         # tests
    python train.py data.csv   # retrain (data not included: it contains sensitive information)

Limitation: the dataset labels closely follow password length, so the rating is not a real security measure.
