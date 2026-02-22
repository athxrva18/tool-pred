import pandas as pd
import pickle
import os
import streamlit as st

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report


MODEL_PATH = "best_model.pkl"


@st.cache_resource
def load_or_train_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        return model, "Loaded Saved Model"

    # Dataset
    data = {
        "query": [
            # ---- AWS ----
            "launch virtual server in cloud","create cloud vm instance","setup object storage bucket",
            "store images in cloud storage","configure cloud network","create private and public subnet",
            "assign permissions to cloud users","manage access policies","setup auto scaling for servers",
            "monitor cpu usage in cloud","enable cloud logging service","deploy serverless function",
            "host static website in cloud","create managed sql database in cloud","fix inbound traffic blocked",
            "ec2 not connecting","cloud server not starting","cant access my cloud instance",
            "create load balancer","attach role to instance","scale instances automatically",
            "create vpc network","cloud database setup","open port 8080 in security group",
            "server timeout in cloud","deploy backend to cloud","create cloud infra manually",
            "setup cloud monitoring alerts","configure object lifecycle rule","create auto scaling policy",

            # ---- Terraform ----
            "automate infrastructure provisioning","create infra using configuration file",
            "write infra as code","apply infrastructure changes","destroy provisioned infrastructure",
            "state file locked error","initialize infrastructure project","create reusable infra module",
            "define variables for infra","plan infrastructure changes","import existing infra resource",
            "fix apply command failure","manage remote backend state","provision ec2 automatically",
            "automate cloud setup","infrastructure automation tool","iac for cloud resources",
            "terraform apply failing","infra not creating properly","automate server creation",
            "script to provision infra","provision vpc automatically","manage infra state file",
            "infra plan shows error","create infra pipeline","automate aws infra",
            "iac tool recommendation","automate cloud deployment","repeatable infra setup",
            "provision multiple environments",

            # ---- Docker ----
            "containerize application","package app into container","run app inside container",
            "create container image","build image from source","run container on port 5000",
            "container exiting immediately","check container logs","push image to registry",
            "multi service container setup","mount local folder in container","reduce image size",
            "dockerize backend app","containarize application","container not starting",
            "run container in background","map port to container","image build failing",
            "optimize container layers","create compose file","container networking issue",
            "stop running container","delete unused images","deploy app as container",
            "package microservice","container crash loop","app works locally not in container",
            "run container with env vars","share data between containers","container setup help",

            # ---- PostgreSQL ----
            "store user details in database","create relational table","insert records into table",
            "optimize slow query","create index on email column","backup database",
            "restore database dump","fix deadlock issue","grant user permissions",
            "create database role","partition large table","run vacuum analyze",
            "database connection refused","increase max connections","export table to csv",
            "query running very slow","database not responding","sql performance issue",
            "manage database users","create primary key","fix duplicate key error",
            "db backup strategy","database replication setup","store login information",
            "persist application data","database schema design","normalize database tables",
            "optimize joins","db high cpu usage","relational db for app",

            # ---- Python ----
            "write script to automate task","read csv and process data","handle runtime exceptions",
            "create virtual environment","install external package","parse json file",
            "filter list items","create class and methods","add logging to program",
            "schedule automation script","automate file processing","rename multiple files automatically",
            "data processing script","write cli tool","script for automation",
            "create rest service using flask","loop through records","handle api response",
            "read excel file programmatically","automate report generation","write unit test",
            "fix module not found error","create requirements file","run background job",
            "handle concurrency with threads","script not running error","create automation program",
            "simple backend logic","generate random data","process text file automatically"
        ],
        "label": (
            ["AWS"] * 30 +
            ["Terraform"] * 30 +
            ["Docker"] * 30 +
            ["PostgreSQL"] * 30 +
            ["Python"] * 30
        )
    }

    df = pd.DataFrame(data)

    models = {
        "Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", MultinomialNB())
        ]),
        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
        ]),
        "Linear SVC": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1,2))),
            ("clf", LinearSVC())
        ])
    }

    best_model = None
    best_score = 0
    best_name = ""

    for name, model in models.items():
        scores = cross_val_score(model, df["query"], df["label"], cv=5)
        mean_score = scores.mean()

        if mean_score > best_score:
            best_score = mean_score
            best_model = model
            best_name = name

    best_model.fit(df["query"], df["label"])

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    return best_model, best_name


best_model, model_name = load_or_train_model()



st.set_page_config(page_title="DevOps Tool Classifier", layout="centered")

st.title("🔍Query Classifier")
st.markdown("Enter a DevOps-related query and get the predicted tool.")

st.sidebar.header("📊 Model Info")
st.sidebar.write(f"Model Used: **{model_name}**")
st.sidebar.write("Classes:")
st.sidebar.write("• AWS")
st.sidebar.write("• Terraform")
st.sidebar.write("• Docker")
st.sidebar.write("• PostgreSQL")
st.sidebar.write("• Python")

user_query = st.text_input("Enter your query:")

if st.button("Predict"):
    if not user_query.strip():
        st.warning("⚠️ Please enter a query.")
    else:
        prediction = best_model.predict([user_query])[0]
        st.success(f"✅ Predicted Tool: **{prediction}**")