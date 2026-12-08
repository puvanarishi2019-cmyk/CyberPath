
import os
import json

import pandas as pd

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash
)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. INITIALIZE FLASK APPLICATION
# ============================================================

app = Flask(__name__)

app.secret_key = "cyberpath_secret_key_change_later"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "cyberpath_data",
    "cybersecurity_topics.csv"
)

PROGRESS_PATH = os.path.join(
    BASE_DIR,
    "cyberpath_data",
    "user_progress.json"
)


# ============================================================
# 2. LOAD CYBERSECURITY DATASET
# ============================================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "Cybersecurity dataset not found. "
        "Please complete Step 3.1.3."
    )

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "Topic",
    "Required_Skill",
    "Difficulty",
    "Career_Path",
    "Resource"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required dataset column: {column}"
        )

df = df.fillna("")


# ============================================================
# 3. DEFINE CAREER AND SKILL OPTIONS
# ============================================================

CAREER_PATHS = [
    "Penetration Tester",
    "Security Analyst",
    "Digital Forensics Analyst"
]

KNOWLEDGE_LEVELS = [
    "Beginner",
    "Intermediate",
    "Advanced"
]

DIFFICULTY_ORDER = {
    "Beginner": 1,
    "Intermediate": 2,
    "Advanced": 3
}


# ============================================================
# 4. CREATE MACHINE-LEARNING SIMILARITY MODEL
# ============================================================

# Convert topic information into text
topic_text = (
    df["Topic"].astype(str) + " " +
    df["Required_Skill"].astype(str) + " " +
    df["Career_Path"].astype(str) + " " +
    df["Difficulty"].astype(str)
)

# TF-IDF converts text into numerical features
vectorizer = TfidfVectorizer()

topic_vectors = vectorizer.fit_transform(topic_text)


# ============================================================
# 5. HYBRID RECOMMENDATION FUNCTION
# ============================================================

def generate_recommendations(profile):

    career_goal = profile.get("career_goal", "")
    knowledge_level = profile.get("knowledge_level", "Beginner")

    existing_skills = profile.get("existing_skills", [])

    if isinstance(existing_skills, str):
        existing_skills = [
            skill.strip()
            for skill in existing_skills.split(",")
            if skill.strip()
        ]

    # Create a query using the user's interests and profile
    user_query = (
        career_goal + " " +
        knowledge_level + " " +
        " ".join(existing_skills)
    )

    user_vector = vectorizer.transform([user_query])

    # Machine-learning similarity score
    similarity_scores = cosine_similarity(
        user_vector,
        topic_vectors
    ).flatten()

    recommendations = []

    user_level = DIFFICULTY_ORDER.get(
        knowledge_level, 1
    )

    for index, row in df.iterrows():

        score = 0.0

        # Rule 1: Career path matching
        if str(row["Career_Path"]).lower() == career_goal.lower():
            score += 40

        # Rule 2: Existing skill matching
        if str(row["Required_Skill"]).lower() in [
            skill.lower() for skill in existing_skills
        ]:
            score += 20

        # Rule 3: Suitable difficulty
        topic_level = DIFFICULTY_ORDER.get(
            str(row["Difficulty"]), 1
        )

        if topic_level <= user_level:
            score += 20

        # Machine-learning similarity contribution
        score += float(similarity_scores[index]) * 20

        recommendations.append({

            "Topic": str(row["Topic"]),
            "Required_Skill": str(row["Required_Skill"]),
            "Difficulty": str(row["Difficulty"]),
            "Career_Path": str(row["Career_Path"]),
            "Resource": str(row["Resource"]),
            "match_percentage": round(min(score, 100), 2)

        })

    # Highest matching topics first
    recommendations.sort(
        key=lambda item: item["match_percentage"],
        reverse=True
    )

    return recommendations


# ============================================================
# 6. SAVE AND LOAD USER PROGRESS
# ============================================================

def load_progress():

    if os.path.exists(PROGRESS_PATH):

        try:
            with open(PROGRESS_PATH, "r", encoding="utf-8") as file:
                return json.load(file)

        except (json.JSONDecodeError, OSError):
            return {}

    return {}


def save_progress(data):

    os.makedirs(
        os.path.dirname(PROGRESS_PATH),
        exist_ok=True
    )

    with open(PROGRESS_PATH, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ============================================================
# 7. HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template("index.html")


# ============================================================
# 8. USER PROFILE PAGE
# ============================================================

@app.route("/profile", methods=["GET", "POST"])
def profile():

    if request.method == "POST":

        user_profile = {

            "name": request.form.get("name", "").strip(),

            "career_goal": request.form.get(
                "career_goal", ""
            ),

            "knowledge_level": request.form.get(
                "knowledge_level", "Beginner"
            ),

            "existing_skills": request.form.getlist(
                "existing_skills"
            ),

            "daily_learning_hours": request.form.get(
                "daily_learning_hours", "1"
            )

        }

        if not user_profile["name"]:
            flash("Please enter your name.")
            return redirect(url_for("profile"))

        if user_profile["career_goal"] not in CAREER_PATHS:
            flash("Please select a valid career goal.")
            return redirect(url_for("profile"))

        if user_profile["knowledge_level"] not in KNOWLEDGE_LEVELS:
            flash("Please select a valid knowledge level.")
            return redirect(url_for("profile"))

        session["user_profile"] = user_profile

        return redirect(url_for("roadmap"))

    return render_template(
        "profile.html",
        career_paths=CAREER_PATHS,
        knowledge_levels=KNOWLEDGE_LEVELS
    )


# ============================================================
# 9. PERSONALIZED ROADMAP PAGE
# ============================================================

@app.route("/roadmap")
def roadmap():

    user_profile = session.get("user_profile")

    if not user_profile:

        return redirect(url_for("profile"))

    recommendations = generate_recommendations(
        user_profile
    )

    saved_data = load_progress()

    completed_topics = saved_data.get(
        "completed_topics", []
    )

    completed_count = len(
        set(completed_topics)
        .intersection(
            {item["Topic"] for item in recommendations}
        )
    )

    total_topics = len(recommendations)

    progress_percentage = (
        completed_count / total_topics * 100
    ) if total_topics else 0

    return render_template(
        "roadmap.html",
        user=user_profile,
        recommendations=recommendations,
        completed_topics=completed_topics,
        progress=round(progress_percentage, 2)
    )


# ============================================================
# 10. UPDATE LEARNING PROGRESS
# ============================================================

@app.route("/complete", methods=["POST"])
def complete():

    if not session.get("user_profile"):

        return redirect(url_for("profile"))

    topic = request.form.get("topic", "")

    valid_topics = set(df["Topic"].astype(str))

    if topic not in valid_topics:

        flash("Invalid topic.")
        return redirect(url_for("roadmap"))

    saved_data = load_progress()

    completed_topics = set(
        saved_data.get("completed_topics", [])
    )

    if topic in completed_topics:

        completed_topics.remove(topic)

    else:

        completed_topics.add(topic)

    saved_data["completed_topics"] = list(
        completed_topics
    )

    save_progress(saved_data)

    return redirect(url_for("roadmap"))


# ============================================================
# 11. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
