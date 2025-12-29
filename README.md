# 🚀 JobMatcher AI

JobMatcher AI is an intelligent career recommendation app built with Streamlit.  
It analyzes your technical and analytical skills to determine which data career best fits you among:

- Data Analyst
- Data Scientist
- Data Engineer
- Machine Learning Engineer

The app combines a semantic scoring engine powered by Sentence Transformers and personalized career guidance generated with Google Gemini AI.

---

## 🧩 Project Structure

```
📦 jobmatcher-ai
├── main.py                # Streamlit application (UI and workflow)
├── job_matcher.py         # Core job matching logic and scoring engine
├── genai_recommender.py   # AI-powered recommendation with Google Gemini
├── preprocessing.py       # NLP text preprocessing utilities
└── README.md              # Documentation
```

---

## ⚙️ Main Features

### 1. Interactive Questionnaire (`main.py`)
A friendly, step-by-step interface built with Streamlit that collects the user’s skills and preferences:

1. Programming languages known  
2. Software engineering experience  
3. Statistical knowledge  
4. Data visualization frequency  
5. Machine learning experience  
6. MLOps / model deployment familiarity  
7. Data pipeline experience  
8. Cloud comfort level  
9. Business vs. engineering preference  

Once completed, JobMatcher AI:

- Computes affinity scores across 4 data careers  
- Displays results using interactive Plotly charts  
- Provides a detailed score breakdown  
- Generates a personalized career recommendation with Google Gemini

---

### 2. Job Matching Engine (`job_matcher.py`)
The recommendation engine defines four data job profiles (skills, tools, and weightings) and computes a match score using semantic similarity between your answers and the skill sets of each job.

Key features:
- Uses `SentenceTransformer` (`all-mpnet-base-v2`) for text embeddings  
- Weighted scoring system across skill categories:
  - Programming
  - Statistics
  - Data Visualization
  - Machine Learning
  - MLOps
  - Distributed Systems
  - Business & Analytical Thinking  
- Generates visual outputs:
  - **Bar Chart** - global affinity per job  
  - **Radar Chart** - skill profile comparison  
  - **Detailed DataFrame** - contribution of each criterion  

---

### 3. Text Preprocessing (`preprocessing.py`)
Cleans and normalizes user input before semantic analysis.  
It uses **NLTK** for tokenization, lemmatization, and stopword removal.

Processing steps:
1. Lowercase conversion  
2. Tokenization with `word_tokenize`  
3. Remove non-alphabetic tokens  
4. POS-aware lemmatization (`WordNetLemmatizer`)  
5. Remove English stopwords (except "not")  

This ensures accurate and consistent vector representations for semantic similarity.

---

### 4. AI-Powered Recommendation (`genai_recommender.py`)
Uses **Google Gemini (2.5 Flash or 2.0 Flash)** to produce professional, natural-language feedback.

- Loads Gemini models dynamically using your API key from `.streamlit/secrets.toml`  
- Generates a structured output:
  1. Confirms or adjusts the suggested job  
  2. Explains why the job fits the user’s skills  
  3. Suggests two skills or tools to improve next  

---

## 🧠 Tech Stack

| Area | Technology |
|------|-------------|
| **Frontend** | Streamlit |
| **Backend / ML** | Sentence Transformers (`all-mpnet-base-v2`), NumPy, Pandas |
| **Visualization** | Plotly |
| **AI Generation** | Google Gemini (`google-generativeai`) |
| **NLP Preprocessing** | NLTK |
| **Language** | Python 3.10+ |

---

## 🚀 Installation & Usage

### 1️⃣ Clone the repository
```bash
git clone https://github.com/your-username/jobmatcher-ai.git
cd jobmatcher-ai
```

### 2️⃣ Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
```

### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

> Example `requirements.txt`:
```txt
streamlit
plotly
sentence-transformers
pandas
numpy
google-generativeai
nltk
```

### 4️⃣ Configure your Gemini API key
Create the file `.streamlit/secrets.toml` in the project root:
```toml
GEMINI_API_KEY = "your_gemini_api_key_here"
```

### 5️⃣ Run the app
```bash
streamlit run main.py
```

---

## 📊 Output Example

Once you complete the questionnaire, you’ll see:

- ✅ Your best match (e.g., *Data Scientist - 85%*)  
- 📈 Affinity charts comparing your profile across jobs  
- 📘 Detailed breakdown of skill scores  
- 💡 AI-generated insights with personalized career advice  

---

## 🔒 Privacy Notice
All processing happens locally through Streamlit.  
User responses are **not stored** or shared externally, except when calling Gemini’s API for text generation.

---

## 👨‍💻 Authors
Developed with ❤️ by **Georges HOUMBADJI & Ahmed HADI GONI BOULAMA**