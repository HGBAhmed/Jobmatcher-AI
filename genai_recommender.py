import google.generativeai as genai
import streamlit as st

# List of model candidates to try in order
# We did not choose any gemini 1.x models in order to have a good generated result
MODEL_CANDIDATES = [
    "gemini-2.5-flash",
    "gemini-2.0-flash"
]

def get_model():
    """Try to load the first available Gemini model from the candidate list."""
    # Load API key
    try:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception as e:
        st.error("Failed to configure the Gemini API. Please check your API key in `.streamlit/secrets.toml`.")
        st.stop()
    
    # Find the right model candidate
    for model_name in MODEL_CANDIDATES:
        try:
            model = genai.GenerativeModel(model_name)
            # Quick sanity check to confirm the model is responsive
            _ = model.generate_content("test", safety_settings=None)
            st.info(f"Using model: **{model_name}**")
            return model
        except Exception as e:
            st.warning(f"Could not load model `{model_name}` ({e}). Trying the next one...")
    st.error("No Gemini model is currently available. Please try again later.")
    st.stop()


def genai_recommender(model, user_inputs, best_job):
    """Generate a career recommendation using Gemini."""
    prompt = f"""
    You are an experienced Career Coach specializing in data roles. 
    Your task is to recommend the most suitable data job for a user based on their profile.
    
    Possible roles: Data Engineer, Data Analyst, Data Scientist, or Machine Learning Engineer.
    
    User profile:
    {user_inputs}
    
    The system currently suggests: {best_job}
    
    Please answer the following questions clearly and concisely:

    1. Based on the user's profile, is this job truly the best fit? If not, which role would be more suitable, and why?
    2. Briefly explain why this job matches the user's skills. Then, suggest two specific skills or tools they should develop next to strengthen their profile.

    Your response should be divided into two numbered parts, matching the questions above. Keep it succinct and professional.
    """

    try:
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        st.error(f"Error during content generation: {e}")
        return "Sorry, I wasn#t able to generate a recommendation right now. Please try again later."
