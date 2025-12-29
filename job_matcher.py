import pandas as pd
import plotly.graph_objects as go
from sentence_transformers import SentenceTransformer, util
import streamlit as st
from preprocessing import preprocess

# Job profiles
JOB_PROFILES = {    
    "Data Engineer": {
        "description": "Builds and maintains data infrastructure and pipelines",
        "competencies": [
            "data pipelines", "ETL processes", "distributed systems",
            "database optimization", "data warehousing", "big data processing",
            "system architecture", "cloud infrastructure", "API development"
        ],
        "tools": ["SQL", "Python", "Scala", "Spark", "Hadoop", "AWS", "Docker", "DBT"],
        "weights": {
            "programming": 0.20,
            "statistics": 0.05,
            "data visualization": 0.05,
            "machine learning": 0.05,
            "mlops": 0.10,
            "distributed systems & data engineering": 0.40,
            "business & analytical thinking": 0.15
        }
    },
    "Data Analyst": {
        "description": "Analyzes data to answer business questions and create visualizations",
        "competencies": [
            "data visualization", "SQL queries", "statistical analysis",
            "business intelligence", "dashboard creation", "Excel expertise",
            "basic statistics", "reporting", "data cleaning", "KPI analysis"
        ],
        "tools": ["Python", "R", "SQL", "Tableau", "Power BI", "Excel"],
        "weights": {
            "programming": 0.10,
            "statistics": 0.15,
            "data visualization": 0.40,
            "machine learning": 0.05,
            "mlops": 0.00,
            "distributed systems & data engineering": 0.05,
            "business & analytical thinking": 0.25
        }
    },
    "Data Scientist": {
        "description": "Develops predictive models and conducts advanced statistical analyses",
        "competencies": [
            "machine learning", "statistical modeling", "predictive analytics",
            "feature engineering", "model evaluation", "hypothesis testing",
            "deep learning", "data exploration", "A/B testing", "algorithms"
        ],
        "tools": ["Python", "R", "SQL", "scikit-learn", "TensorFlow", "PyTorch"],
        "weights": {
            "programming": 0.15,
            "statistics": 0.25,
            "data visualization": 0.15,
            "machine learning": 0.20,
            "mlops": 0.05,
            "distributed systems & data engineering": 0.05,
            "business & analytical thinking": 0.15
        }
    },
    "Machine Learning Engineer": {
        "description": "Puts ML models into production and manages MLOps infrastructure",
        "competencies": [
            "model deployment", "MLOps", "production systems", "model optimization",
            "API development", "containerization", "CI/CD pipelines",
            "model monitoring", "scalability", "performance optimization"
        ],
        "tools": ["Python", "Docker", "Kubernetes", "AWS", "MLflow", "FastAPI"],
        "weights": {            
            "programming": 0.20,
            "statistics": 0.10,
            "data visualization": 0.05,
            "machine learning": 0.20,
            "mlops": 0.20,
            "distributed systems & data engineering": 0.15,
            "business & analytical thinking": 0.10
        }
    }    
}

# Cache the resource for future loading
@st.cache_resource
def load_semantic_model():
    """Load the SBERT model"""
    return SentenceTransformer("all-mpnet-base-v2", device="cpu")

class JobMatcher:
    
    def __init__(self):
        self.model = load_semantic_model()
        self.job_profiles = JOB_PROFILES
        # Encoding of skills for each profession
        self.job_embeddings = {}
        for job, profile in self.job_profiles.items():
            competencies_text = " ".join(profile["competencies"])
            self.job_embeddings[job] = self.model.encode(competencies_text, convert_to_tensor=True)
    
    
    # Processing the question about the languages (1)
    def score_languages(self, chosen_languages, job):
        """Score based on programming languages"""
        if not chosen_languages:
            return 0.0
        job_tools = self.job_profiles[job]["tools"]
        # Find the intersection between the chosen languages and the jobs tools
        # and compute the proportion of tools
        matches = len(set(chosen_languages) & set(job_tools))
        return min(matches / len(job_tools), 1.0)
    
    
    # Processing the question about engineering experience (2)
    def score_engineering(self, engineering_experience, job):
        """Semantic analysis of engineering competency descriptions"""
        if not engineering_experience or len(engineering_experience.strip()) < 10:
            return 0.5  # Neutral score if no text

        # Encode user inputs
        engineering_experience = preprocess(engineering_experience) # preprocessing
        user_embedding = self.model.encode(engineering_experience, convert_to_tensor=True)

        # Calculatessimilarity with job skills
        similarity = util.cos_sim(user_embedding, self.job_embeddings[job])[0][0].item()

        return max(0, similarity)  # Ensure a positive score


    # Processing question about level of statistics (3)
    def score_stats(self, chosen_stats_level, job):
        """Normalized score for statistics"""
        
        # Define a dictionary that maps each answer to a defined level (from 0 to 1)
        stats_map = {
            "I know very basic ideas such as averages or percentages, but I rarely use statistics in my work.": 0.0,
            "I understand basic statistical measures (mean, variance, correlation) and simple probability ideas.": 0.25,
            "I can apply statistical concepts like hypothesis testing, confidence intervals, and simple regression models.": 0.5,
            "I am comfortable using statistical modeling techniques such as multiple regression, ANOVA, or time-series analysis.": 0.75,
            "I have an advanced understanding of statistics, including probabilistic modeling, Bayesian inference, and experimental design.": 1.0
        }
        return stats_map.get(chosen_stats_level, 0.0)

    # Processing the question about the data visualization experience (4)
    def score_dataviz(self, chosen_dataviz_frequency, job):
        """Score for data visualization"""
        freq_map = {
            "Never": 0.0,
            "Rarely": 0.25,
            "Sometimes": 0.5,
            "Often": 0.75,
            "Very often": 1.0
        }
        return freq_map.get(chosen_dataviz_frequency, 0.0)


    # Processing the question about the machine learning experience (5)
    def score_ml_development(self, ml_development_experience, job):
        """Semantic analysis of level in the development of machine learning models"""
        if not ml_development_experience or len(ml_development_experience.strip()) < 10:
            return 0.5  # Neutral score if no text

        # Encode user inputs
        ml_development_experience = preprocess(ml_development_experience)
        user_embedding = self.model.encode(ml_development_experience, convert_to_tensor=True)

        # Calculates similarity with job skills
        similarity = util.cos_sim(user_embedding, self.job_embeddings[job])[0][0].item()

        return max(0, similarity)  # Ensure a positive score


    # Processing the question about machine learning operations (mlops) experience (6)
    def score_ml_deployment(self, chosen_mlops_experience, job):
        """Score for model deployment"""
        deploy_map = {
            "Not yet - I have never deployed a machine learning model.": 0.0,
            "Yes - I have only tested models locally (e.g., in Jupyter notebooks or small scripts).": 0.33,
            "Yes - I have deployed models on a simple server or cloud environment (e.g., using Flask, FastAPI, or Docker).": 0.67,
            "Yes - I have built production-grade deployments with CI/CD pipelines, monitoring, and scaling (full MLOps setup).": 1.0
        }
        return deploy_map.get(chosen_mlops_experience, 0.0)
    
    
    # Processing the question about pipeline / distributed systems experience (7)
    def score_systems(self, pipeline_experience, job):
        """Semantic analysis of level in distributed systems"""
        if not pipeline_experience or len(pipeline_experience.strip()) < 10:
            return 0.5  # Neutral score if no text

        # Encode user inputs
        pipeline_experience = preprocess(pipeline_experience)
        user_embedding = self.model.encode(pipeline_experience, convert_to_tensor=True)

        # Calculates similarity with job skills
        similarity = util.cos_sim(user_embedding, self.job_embeddings[job])[0][0].item()

        return max(0, similarity)  # Ensure a positive score

    
    # Processing question about comfort with cloud tools (8)
    def score_cloud(self, comfort_with_cloud, job):
        """Score for cloud comfort"""
        return comfort_with_cloud / 5.0

    # Processing question about the focus (business / engineering) (9)
    def score_focus(self, chosen_focus: str, job: str) -> float:
        """Compute a score based on business vs technical focus preference."""
        chosen_focus = chosen_focus.lower()

        # Mapping of ideal focus keywords for each job
        ideal_focus = {
            "data analyst": "business",
            "data engineer": "systems",
            "ml engineer": "systems",
            "data scientist": "mix"
        }

        # Retrieve ideal focus for the job
        job_focus = ideal_focus.get(job.lower(), "mix")

        # Define base scores depending on alignment
        if job_focus in chosen_focus:
            return 1.0
        elif "mix" in chosen_focus:
            return 0.6 if job_focus != "mix" else 1.0
        else:
            return 0.7 if job_focus == "mix" else 0.2
        
        
    # Calculate the score for a given job (between 0 and 1).
    def calculate_job_score(self, responses, job):
        """Calculate the total score for a given job"""
        weights = self.job_profiles[job]["weights"]
            
        # Dictionary that contains the computed scores by blocks of competencies
        # For blocks linked to two or more questions of the questionnaire, we compute the average.    
        scores = {
            "programming": 
                (self.score_languages(responses.get("chosen_language"), job) 
                 + self.score_engineering(responses.get("engineering_experience"), job)) / 2.0,
            "statistics": self.score_stats(responses.get("chosen_stats_level"), job),
            "data visualization": self.score_dataviz(responses.get("chosen_dataviz_frequency"), job),
            "machine learning": self.score_ml_development(responses.get("ml_development_experience"), job),
            "mlops": self.score_ml_deployment(responses.get("chosen_mlops_experience"), job),
            "distributed systems & data engineering": (self.score_systems(responses.get("pipeline_experience"), job) 
                                                       + self.score_cloud(responses.get("comfort_with_cloud"), job)) / 2.0,
            "business & analytical thinking": self.score_focus(responses.get("chosen_focus"), job)
        }
        
        # Total weighted score (score * weight)
        # It helps to have the global score for a defined job. 
        # The score is between 0 and 1.
        total_score = sum(scores[key] * weights[key] for key in scores.keys())

        return {
            "job": job,
            "total_score": round(total_score, 3),
            "detailed_scores": scores,
            "weights": weights
        }

    # Job recommendation
    def recommend_jobs(self, responses):
        """Recommends jobs ranked by score"""
        results = []
        
        # We compute the job scores of all of our four jobs
        for job in self.job_profiles.keys():
            score_info = self.calculate_job_score(responses, job)
            results.append(score_info)

        # Sort by descending score (the job with the highest total score comes in first place)
        results.sort(key=lambda x: x["total_score"], reverse=True)

        return results


# Creation of radar chart to have a global view of the candidate scores in the four jobs
def create_radar_chart(results):
    """Create a radar chart comparing the 4 professions"""
    # Extract the scoring categories (same for all jobs)
    categories = [category for category in JOB_PROFILES["Data Scientist"]["weights"]] 

    fig = go.Figure()

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A'] # Distinct colors per job

    # Add one polar plot per job profile
    for i, result in enumerate(results):
        scores = result["detailed_scores"]
        # Extract the score for each category in the correct order
        values = [scores[category] for category in categories]

        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill="toself",              # Fill the radar area
            name=result["job"],         # Legend label
            line=dict(color=colors[i])  # Job-specific color
        ))

    # Configure chart appearance
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1])
        ),
        showlegend=True,
        title="Comparison of your profile with each job"
    )
    return fig


def create_bar_chart(results):
    """Create a bar chart of total scores"""
    # Extract job names and global scores
    jobs = [r["job"] for r in results]
    scores = [r["total_score"] for r in results]

    # Highlight the best-matching job in red, others in grey
    colors = ["#FF6B6B" if i == 0 else "#95a5a6" for i in range(len(jobs))]

    # Create a simple horizontal bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=scores,
            y=jobs,
            orientation="h",
            marker=dict(color=colors),
            text=[f"{s:.1%}" for s in scores], # Display % on each bar
            textposition="auto",
        )
    ])

    # Adjust layout for better readability
    fig.update_layout(
        title="Affinity Score by Job",
        xaxis_title="Affinity Score",
        yaxis_title="Job",
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        height=300
    )

    return fig


def display_detailed_breakdown(result):
    """Displays detailed scores for a job"""
    st.markdown(f"### Detail for **{result["job"]}**")

    scores = result["detailed_scores"]
    weights = result["weights"]

    total_score = sum(scores[key] * weights[key] for key in scores.keys())


    df_data = []
    # Build a table showing each criterion, user score, weight, and weighted contribution
    for key in scores.keys():
        contrib = scores[key] * weights[key]
        df_data.append({
            "Criterion": key.title(),
            "Your Score": f"{scores[key]:.1%}",
            "Weight": f"{weights[key]:.0%}",
            "Contribution": f"{(contrib / total_score):.1%}"
        })
        
    # Display the results in a clean, responsive Streamlit dataframe
    df = pd.DataFrame(df_data)
    st.dataframe(df, width="stretch", hide_index=True)
