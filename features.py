"""Feature extraction shared by training and the web app."""
import string
import pandas as pd

def features(passwords):
    count = lambda chars: passwords.map(lambda s: sum(c in chars for c in s))
    X = pd.DataFrame({
        "length": passwords.str.len(),
        "uppercase": count(set(string.ascii_uppercase)),
        "lowercase": count(set(string.ascii_lowercase)),
        "numeric": count(set(string.digits)),
    })
    X["special"] = X.length - X.uppercase - X.lowercase - X.numeric  # includes spaces
    return X
