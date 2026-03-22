from flask import Flask, render_template, request
import pandas as pd
import os
from collections import Counter

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# store data between pages
data_store = {
    "labels": [],
    "values": [],
    "itemsets": [],
    "rules": [],
    "total": 0
}


# ---------------- HOME ----------------

@app.route("/")
def home():
    return render_template("home.html")


# ---------------- ANALYZE ----------------

@app.route("/analyze", methods=["POST"])
def analyze():

    file = request.files["file"]

    support = float(request.form["support"])
    confidence = float(request.form["confidence"])

    path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(path)

    # read transactions

    with open(path) as f:
        transactions = [
            line.strip().split(",")
            for line in f
        ]

    # product count

    flat = [
        item
        for sub in transactions
        for item in sub
    ]

    counter = Counter(flat)

    labels = list(counter.keys())
    values = list(counter.values())

    # encoding

    te = TransactionEncoder()

    te_data = te.fit(transactions).transform(
        transactions
    )

    df = pd.DataFrame(
        te_data,
        columns=te.columns_
    )

    # frequent itemsets

    freq = apriori(
        df,
        min_support=support,
        use_colnames=True
    )

    itemsets = []

    for _, row in freq.iterrows():

        itemsets.append({
            "items": ",".join(
                list(row["itemsets"])
            ),
            "support": round(
                row["support"], 2
            )
        })

    # rules

    rules_df = association_rules(
        freq,
        metric="confidence",
        min_threshold=confidence
    )

    rules = []

    for _, row in rules_df.iterrows():

        rules.append({
            "A": ",".join(
                list(row["antecedents"])
            ),
            "B": ",".join(
                list(row["consequents"])
            ),
            "support": round(
                row["support"], 2
            ),
            "confidence": round(
                row["confidence"], 2
            ),
            "lift": round(
                row["lift"], 2
            )
        })

    # save globally

    data_store["labels"] = labels
    data_store["values"] = values
    data_store["itemsets"] = itemsets
    data_store["rules"] = rules
    data_store["total"] = len(transactions)

    return render_template(
        "dashboard.html",
        labels=labels,
        values=values,
        total=len(transactions),
        rules=len(rules)
    )


# ---------------- DASHBOARD ----------------

@app.route("/dashboard")
def dashboard():

    return render_template(
        "dashboard.html",
        labels=data_store.get("labels", []),
        values=data_store.get("values", []),
        total=data_store.get("total", 0),
        rules=len(data_store.get("rules", []))
    )


# ---------------- ITEMSETS ----------------

@app.route("/itemsets")
def itemsets():

    return render_template(
        "itemsets.html",
        itemsets=data_store.get("itemsets", [])
    )


# ---------------- RULES ----------------

@app.route("/rules")
def rules():

    return render_template(
        "rules.html",
        rules=data_store.get("rules", [])
    )


# ---------------- RECOMMEND ----------------

@app.route("/recommend")
def recommend():

    return render_template(
        "recommend.html",
        rules=data_store.get("rules", [])
    )


# ---------------- ABOUT ----------------

@app.route("/about")
def about():
    return render_template("about.html")


# ---------------- RUN ----------------

if __name__ == "__main__":
    app.run(debug=True)