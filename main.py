import streamlit as st
from job_matcher import *
from genai_recommender import *


# Page configurations
st.set_page_config(
    # Title and icon for the browser's tab bar:
    page_title="JobMatcher AI",
    page_icon="🚀",
    layout="centered"
)

st.markdown(
    """
    <style>
        /* Page margins */
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
            padding-left: 1rem;
            padding-right: 1rem; 
            max-width: 100%;
            width: 50%;
        }
    </style>
    """,
    unsafe_allow_html=True
)

# To contain recommendations results
results = []

# Header / Title
st.markdown(
    """
    <h1 style='text-align: center;'>
        🚀 Welcome to JobMatcher <span style='color:#4285f4;'>AI</span>
    </h1>
    """,
    unsafe_allow_html=True
)

# Subheader
st.markdown(
    """
    <p style='font-size:18px; line-height:1.5;'>
        Match your skills to the right data career -
        <span style='color:#16a34a; font-weight:600;'>Data Engineer</span>, 
        <span style='color:#16a34a; font-weight:600;'>Data Analyst</span>, 
        <span style='color:#16a34a; font-weight:600;'>Data Scientist</span>, or 
        <span style='color:#16a34a; font-weight:600;'>Machine Learning Engineer</span>.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# 1. Programming experience
st.markdown("##### 1. **Which of these languages do you know (even at a beginner level) ?**")
languages = ["Python", "R", "SQL", "Scala", "Java", "C++"]
chosen_languages = st.multiselect("Select your languages", languages)
st.markdown("")

# 2. Software engineering experience
st.markdown("##### 2. **Describe your experience with software engineering tools and practices.**")
st.markdown(
    "*For example: version control with Git, writing tests, using Docker, or setting up CI/CD pipelines.* "
    "Tell us how comfortable you are with these tools and how often you use them in your work."
)
engineering_experience = st.text_area(
    "Write your answer here",
    placeholder="Example: I use Git daily for version control, write unit tests occasionally, and have some experience with Docker for deployment..."
)

# 3. Level in statistics and probability
stats_levels = [
    "I know very basic ideas such as averages or percentages, but I rarely use statistics in my work.",
    "I understand basic statistical measures (mean, variance, correlation) and simple probability ideas.",
    "I can apply statistical concepts like hypothesis testing, confidence intervals, and simple regression models.",
    "I am comfortable using statistical modeling techniques such as multiple regression, ANOVA, or time-series analysis.",
    "I have an advanced understanding of statistics, including probabilistic modeling, Bayesian inference, and experimental design."
]
st.markdown("##### 3. **Which of these statements best describes your knowledge and use of statistics and probability?**")
chosen_stats_level = st.radio("2. Choose between these options", index=None, options=stats_levels)
st.markdown("")

# 4. Experience in data visualization
dataviz_frequencies = ["Never", "Rarely", "Sometimes", "Often", "Very often"]
st.markdown("##### 4. **How often do you create dashboards or data visualizations ?**")
chosen_dataviz_frequency = st.pills("Choose frequency", dataviz_frequencies)
st.markdown("")

# 5. Familiarity with machine learning models
st.markdown("##### 5. **Describe your experience with developing machine learning models.**")
ml_development_experience = st.text_area(
    "Explain here the types of models, tools, or problems you have dealt with",
    placeholder="Example: I developed predictive models using Python and machine learning frameworks."
)
st.markdown("")

# 6. Familiarity with model deployment
st.markdown("##### 6. **Have you ever deployed a machine learning model ?**")
mlops_experiences = [
    "Not yet - I have never deployed a machine learning model.",
    "Yes - I have only tested models locally (e.g., in Jupyter notebooks or small scripts).",
    "Yes - I have deployed models on a simple server or cloud environment (e.g., using Flask, FastAPI, or Docker).",
    "Yes - I have built production-grade deployments with CI/CD pipelines, monitoring, and scaling (full MLOps setup)."
]
chosen_mlops_experience = st.radio("Choose between these options", index=None, options=mlops_experiences)
st.markdown("")

# 7. Knowledge of distributed systems and pipelines
st.markdown("##### 7. **Have you ever built or managed a data pipeline? If so, describe the tools and your role.**")
pipeline_experience = st.text_area(
    "Describe your experience with distributed systems or ETL here.",
    placeholder="Example: I designed and implemented a scalable ETL pipeline with PySpark and Apache Airflow, orchestrating data from AWS S3."
)

# 8. Comfort with cloud infrastructure
st.markdown("##### 8. **How comfortable are you with cloud environments (AWS, GCP, Azure) ?**")
comfort_with_cloud = st.slider("Move the slider to indicate your comfort level (0 = no experience, 5 = expert).", 0, 5)
st.markdown("")

# 9. Business vs Engineering Focus
st.markdown("##### 9. **Do you prefer solving business problems or building technical systems ?**")
focuses =  ["I like analyzing data to answer business questions.",
            "I like building systems, tools, and infrastructure.",
            "I enjoy a mix of both."]
chosen_focus = st.radio("Choose your preference", index=None, options=focuses)
st.markdown("")


st.divider()


# Agreement
agree = st.checkbox("I consent to my answers being processed for the purpose of generating my job profile.")
st.markdown("")

# Session state management
# show_results state allow us to know if we should compute the answer and display
# the various charts 
if "show_results" not in st.session_state:
    st.session_state.show_results = False


submit_btn = st.button("Run JobMatcher AI", icon="🔥", type="primary")

if submit_btn:
    # If there is no agreement, we can't process the user data
    if not agree:
        st.markdown("You should accept the conditions.")
    else:
        # Error handling (when the user does not fill text fields or does not select a choice for a question)
        if not chosen_languages:
            st.error("Please select at least one programming language.", icon="🚨")
        elif not engineering_experience:
            st.error("Please describe your experience with software engineering.", icon="🚨")
        elif not chosen_stats_level:
            st.error("Please rate your comfort with statistics and probability.", icon="🚨")
        elif not chosen_dataviz_frequency:
            st.error("Please indicate how often you create data visualizations.", icon="🚨")
        elif not ml_development_experience:
            st.error("Please describe your experience with machine learning.", icon="🚨")
        elif not chosen_mlops_experience:
            st.error("Please describe your experience with deploying ML models.", icon="🚨")
        elif not pipeline_experience:
            st.error("Please describe your experience with distributed systems or data pipelines.", icon="🚨")
        elif not chosen_focus:
            st.error("Please indicate whether you prefer business or engineering-oriented work.", icon="🚨")
        else:
            # Dictionary containing all of the answers
            responses = {
                "chosen_language": chosen_languages,
                "engineering_experience": engineering_experience,
                "chosen_stats_level": chosen_stats_level,            
                "chosen_dataviz_frequency": chosen_dataviz_frequency,
                "ml_development_experience": ml_development_experience,
                "chosen_mlops_experience": chosen_mlops_experience,
                "pipeline_experience": pipeline_experience,
                "comfort_with_cloud": comfort_with_cloud,
                "chosen_focus": chosen_focus
            }
            
            st.session_state.show_results = True
            st.session_state.responses = responses  # results saving


if st.session_state.show_results:
    # Initializes the matcher and obtains recommendations
    with st.spinner(" Analyzing your profile... "):
        matcher = JobMatcher()
        results = matcher.recommend_jobs(st.session_state.responses)

    st.success(" Analysis complete !")
    st.divider()

    # Displays the recommended occupation
    top_job = results[0]
    st.markdown(f"##  Your Best Match: **{top_job["job"]}**")
    st.markdown(f"**Affinity score :** {top_job["total_score"]:.1%}")
    st.markdown(f"*{JOB_PROFILES[top_job["job"]]["description"]}*")
    st.markdown("")

    # Bar chart of scores
    st.plotly_chart(create_bar_chart(results), use_container_width=True)

    # Radar chart
    st.plotly_chart(create_radar_chart(results), use_container_width=True)

    # Details for each profession
    st.divider()
    st.markdown("## Detailed Analysis")

    for result in results:
        with st.expander(f"**{result["job"]}** - Score: {result["total_score"]:.1%}"):
            display_detailed_breakdown(result)

    # AI recommendation
    st.markdown("### 💡 AI Recommendation")
    
    # Load the best available model
    model = get_model()
    st.markdown(genai_recommender(model, st.session_state.responses, top_job))