from app import app

c = app.test_client()
cases = {"abc123": 0, "Hello@2024": 1, "T7#kd92!LmQpz8$x": 2}  # made-up examples
for pw, want in cases.items():
    r = c.post("/predict", json={"password": pw})
    assert r.status_code == 200 and r.get_json()["strength"] == want, (pw, r.get_json())
for bad in ({"password": ""}, {"password": 5}, {}, [1], {"password": "a" * 300}):
    assert c.post("/predict", json=bad).status_code == 400, bad
assert c.get("/").status_code == 200
print("All tests passed")
