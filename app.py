import streamlit as st
# pyrefly: ignore [missing-import]
import fitz  # PyMuPDF
# pyrefly: ignore [missing-import]
from pymongo import MongoClient
import os
from datetime import datetime
from dotenv import load_dotenv
import json

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# MongoDB Setup
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "job_tracker_db"
COLLECTION_NAME = "applications"

@st.cache_resource
def get_mongo_collection():
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    db = client[DB_NAME]
    return db[COLLECTION_NAME]

def extract_text_from_pdf(pdf_file):
    pdf_file.seek(0)
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def analyze_resume_jd(resume_text, jd_text):
    # Retrieve API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("Google API Key is not set. Please add it to your .env file.")
        return None

    # We use gemini-2.5-flash for best capabilities with free-tier quota
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, google_api_key=google_api_key)
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=google_api_key)
    
    # 1. Extract keywords from JD using LangChain
    jd_extraction_prompt = PromptTemplate(
        input_variables=["jd"],
        template="Extract the key skills, tools, and core requirements from the following Job Description. Return them as a comma-separated list of keywords only.\n\nJob Description:\n{jd}\n\nKeywords:"
    )
    jd_chain = jd_extraction_prompt | llm
    jd_keywords_str = jd_chain.invoke({"jd": jd_text}).content
    
    # 2. Semantic search using ChromaDB
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    resume_chunks = text_splitter.split_text(resume_text)
    docs = [Document(page_content=chunk) for chunk in resume_chunks]
    
    # Using ephemeral Chroma vectorstore for this analysis
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    
    # Retrieve relevant resume parts based on the JD text
    relevant_resume_chunks = retriever.invoke(jd_text)
    relevant_resume_context = "\n".join([d.page_content for d in relevant_resume_chunks])
    
    # 3. Use Gemini to compare and score
    comparison_prompt = PromptTemplate(
        input_variables=["resume", "jd", "jd_keywords"],
        template="""You are an expert ATS (Applicant Tracking System) and Career Coach.
Compare the applicant's resume with the Job Description based on the extracted keywords and overall fit.

Job Description:
{jd}

Extracted JD Keywords:
{jd_keywords}

Applicant's Resume (Relevant parts extracted via semantic search):
{resume}

You must respond ONLY with a valid JSON object. Do not include markdown formatting like ```json or any other text.
The JSON format must strictly be:
{{
  "score": <match percentage from 0 to 100 as integer>,
  "matched_keywords": ["keyword1", "keyword2"],
  "missing_keywords": [
    {{"keyword": "keyword3", "priority": "high"}},
    {{"keyword": "keyword4", "priority": "medium"}},
    {{"keyword": "keyword5", "priority": "low"}}
  ],
  "suggestion": "<One paragraph specific suggestion on how to improve the resume for this role>"
}}
"""
    )
    
    comparison_chain = comparison_prompt | llm
    result_str = comparison_chain.invoke({
        "resume": relevant_resume_context,
        "jd": jd_text,
        "jd_keywords": jd_keywords_str
    }).content
    
    # Parse JSON output
    try:
        # Strip potential markdown formatting
        cleaned_result = result_str.strip()
        if cleaned_result.startswith("```json"):
            cleaned_result = cleaned_result[7:-3].strip()
        elif cleaned_result.startswith("```"):
            cleaned_result = cleaned_result[3:-3].strip()
            
        result = json.loads(cleaned_result)
        return result
    except Exception as e:
        st.error("Failed to parse Gemini output into JSON. Model might have returned unexpected text.")
        st.write("Raw output:", result_str)
        return None

def generate_cover_letter(resume_text, jd_text, job_title, company):
    # Retrieve API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("Google API Key is not set. Please add it to your .env file.")
        return None

    # We use gemini-2.5-flash for best capabilities
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7, google_api_key=google_api_key)
    
    prompt = PromptTemplate(
        input_variables=["resume", "jd", "job_title", "company"],
        template="""You are a professional career coach and expert resume writer.
Write a highly compelling, tailored Cover Letter for the following job application:
Job Title: {job_title}
Company: {company}

Job Description:
{jd}

Applicant's Resume Context:
{resume}

The cover letter should be professional, persuasive, and directly map the applicant's experience to the key requirements of the job. It should highlight relevant skills and achievements and explain why they are a great fit. Format it as a standard professional cover letter with placeholders (like [Your Name], [Date]) where necessary. Do not include markdown formatting code blocks (like ```markdown), just return the plain markdown text.
"""
    )
    
    chain = prompt | llm
    try:
        response = chain.invoke({
            "resume": resume_text,
            "jd": jd_text,
            "job_title": job_title,
            "company": company
        })
        return response.content
    except Exception as e:
        st.error(f"Error generating cover letter: {e}")
        return None

def generate_tailored_resume_points(resume_text, jd_text, missing_keywords):
    # Retrieve API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("Google API Key is not set. Please add it to your .env file.")
        return None

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5, google_api_key=google_api_key)
    
    if missing_keywords and isinstance(missing_keywords[0], dict):
        keywords_str = ", ".join([mk.get('keyword', '') for mk in missing_keywords])
    else:
        keywords_str = ", ".join(missing_keywords)
        
    prompt = PromptTemplate(
        input_variables=["resume", "jd", "keywords"],
        template="""You are an expert resume writer. 
Compare the applicant's resume with the job description, focusing on the following missing keywords/skills: {keywords}.

Applicant's Resume Context:
{resume}

Job Description:
{jd}

Suggest:
1. A tailored Professional Summary (2-3 sentences) that highlights the candidate's alignment with the role.
2. 3-5 tailored Bullet Points for the Work Experience section. These bullet points should naturally incorporate the missing keywords while remaining grounded in the applicant's existing experience (e.g., rephrasing or adding context where appropriate). Do not make up fake jobs or degrees, but suggest how to phrase existing achievements to highlight these key skills.

Format the output clearly using markdown headers and bullet points.
"""
    )
    
    chain = prompt | llm
    try:
        response = chain.invoke({
            "resume": resume_text,
            "jd": jd_text,
            "keywords": keywords_str
        })
        return response.content
    except Exception as e:
        st.error(f"Error generating tailored resume points: {e}")
        return None

def generate_tailored_resume(resume_text, jd_text, missing_keywords):
    # Retrieve API key
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        st.error("Google API Key is not set. Please add it to your .env file.")
        return None

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.5, google_api_key=google_api_key)
    
    if missing_keywords and isinstance(missing_keywords[0], dict):
        keywords_str = ", ".join([mk.get('keyword', '') for mk in missing_keywords])
    else:
        keywords_str = ", ".join(missing_keywords)
        
    prompt = PromptTemplate(
        input_variables=["resume", "jd", "keywords"],
        template="""You are an expert resume writer and career coach.
Your task is to rewrite the applicant's resume to tailor it specifically for the job description, seamlessly incorporating the missing keywords/skills.

Applicant's Original Resume:
{resume}

Job Description:
{jd}

Missing Keywords/Skills to incorporate:
{keywords}

Instructions:
1. Keep the candidate's real experience, company names, dates, education, and titles. Do not fabricate roles, achievements, or credentials.
2. Rephrase bullet points under their work experience and project descriptions to highlight these missing keywords naturally.
3. If they have a "Skills" section, integrate the missing skills where appropriate.
4. Output the complete, updated resume formatted in clean markdown. Do not include markdown code fence formatting (like ```markdown), just return the plain markdown content itself.
"""
    )
    
    chain = prompt | llm
    try:
        response = chain.invoke({
            "resume": resume_text,
            "jd": jd_text,
            "keywords": keywords_str
        })
        return response.content
    except Exception as e:
        st.error(f"Error generating tailored resume: {e}")
        return None

def display_results(app_data, is_history=False):
    st.markdown("---")
    st.header(f"📊 Match Results for {app_data.get('job_title')} @ {app_data.get('company')}")
    if is_history:
        timestamp_val = app_data.get('timestamp')
        if timestamp_val:
            st.caption(f"Analyzed on: {timestamp_val.strftime('%Y-%m-%d %H:%M')}")
            
    # Display Score Ring using columns and progress
    score = app_data.get("score", 0)
    score_col, empty_col = st.columns([1, 3])
    with score_col:
        st.metric(label="Match Score", value=f"{score}%")
    st.progress(score / 100.0)
    
    st.markdown("---")
    
    # Keyword Analysis Columns
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        st.subheader("✅ Matched Keywords")
        matched = app_data.get("matched_keywords", [])
        if matched:
            for k in matched:
                st.markdown(f"- **{k}**")
        else:
            st.write("No direct matches found.")
            
    with res_col2:
        st.subheader("❌ Missing Keywords")
        missing = app_data.get("missing_keywords", [])
        if missing:
            for mk in missing:
                if isinstance(mk, dict):
                    keyword = mk.get('keyword')
                    priority = mk.get('priority', 'low').lower()
                else:
                    keyword = mk
                    priority = 'low'
                    
                if priority == "high":
                    st.markdown(f"- **{keyword}** :red[(High Priority)]")
                elif priority == "medium":
                    st.markdown(f"- **{keyword}** :orange[(Medium Priority)]")
                else:
                    st.markdown(f"- **{keyword}** :blue[(Low Priority)]")
        else:
            st.write("No missing keywords identified.")
            
    st.markdown("---")
    st.subheader("💡 Improvement Suggestion")
    st.info(app_data.get("suggestion", "No suggestion provided."))
    
    st.markdown("---")
    st.header("✨ AI Tailoring Assistant")
    
    resume_text = app_data.get("resume_text")
    jd_text = app_data.get("jd_text")
    
    if not resume_text or not jd_text:
        st.warning("⚠️ Resume and Job Description texts were not stored in this historical record. Please perform a new analysis to generate tailored materials.")
        return
        
    tab_cl, tab_resume, tab_full_resume = st.tabs(["✉️ Tailored Cover Letter", "📝 Resume Bullet Optimizer", "📄 Full Tailored Resume"])
    
    cover_letter = app_data.get("cover_letter", "")
    tailored_points = app_data.get("tailored_points", "")
    tailored_resume = app_data.get("tailored_resume", "")
    
    with tab_cl:
        st.subheader("Tailored Cover Letter")
        st.write("Generate a customized, professional cover letter mapping your skills directly to this role.")
        
        if cover_letter:
            st.markdown(cover_letter)
            st.download_button(
                label="📥 Download Cover Letter (.txt)",
                data=cover_letter,
                file_name=f"Cover_Letter_{app_data.get('company').replace(' ', '_')}_{app_data.get('job_title').replace(' ', '_')}.txt",
                mime="text/plain",
                key=f"dl_cl_{app_data.get('_id')}"
            )
        else:
            if st.button("✨ Generate Cover Letter", key=f"gen_cl_{app_data.get('_id')}"):
                with st.spinner("Writing cover letter using Gemini..."):
                    cl_content = generate_cover_letter(resume_text, jd_text, app_data.get("job_title"), app_data.get("company"))
                    if cl_content:
                        if app_data.get("_id"):
                            try:
                                collection = get_mongo_collection()
                                collection.update_one({"_id": app_data["_id"]}, {"$set": {"cover_letter": cl_content}})
                            except Exception as e:
                                st.warning(f"Failed to update MongoDB: {e}")
                                
                        # Update the state of current app to display immediately
                        app_data["cover_letter"] = cl_content
                        if st.session_state["current_analysis"] is not None and st.session_state["current_analysis"].get("_id") == app_data.get("_id"):
                            st.session_state["current_analysis"]["cover_letter"] = cl_content
                            
                        st.success("Cover letter generated!")
                        st.rerun()
                        
    with tab_resume:
        st.subheader("Tailored Resume Optimizer")
        st.write("Generate suggested professional summaries and bullet points incorporating the missing keywords.")
        
        if tailored_points:
            st.markdown(tailored_points)
            st.download_button(
                label="📥 Download Suggestions (.txt)",
                data=tailored_points,
                file_name=f"Resume_Optimization_{app_data.get('company').replace(' ', '_')}.txt",
                mime="text/plain",
                key=f"dl_tp_{app_data.get('_id')}"
            )
        else:
            if st.button("✨ Generate Tailored Points", key=f"gen_tp_{app_data.get('_id')}"):
                with st.spinner("Optimizing resume points using Gemini..."):
                    tp_content = generate_tailored_resume_points(resume_text, jd_text, app_data.get("missing_keywords", []))
                    if tp_content:
                        if app_data.get("_id"):
                            try:
                                collection = get_mongo_collection()
                                collection.update_one({"_id": app_data["_id"]}, {"$set": {"tailored_points": tp_content}})
                            except Exception as e:
                                st.warning(f"Failed to update MongoDB: {e}")
                                
                        app_data["tailored_points"] = tp_content
                        if st.session_state["current_analysis"] is not None and st.session_state["current_analysis"].get("_id") == app_data.get("_id"):
                            st.session_state["current_analysis"]["tailored_points"] = tp_content
                            
                        st.success("Tailored resume suggestions generated!")
                        st.rerun()

    with tab_full_resume:
        st.subheader("Full Tailored Resume")
        st.write("Generate a complete rewritten version of your resume in markdown, tailoring your experience and skills to include the missing keywords.")
        
        if tailored_resume:
            st.markdown(tailored_resume)
            st.download_button(
                label="📥 Download Tailored Resume (.md)",
                data=tailored_resume,
                file_name=f"Tailored_Resume_{app_data.get('company').replace(' ', '_')}_{app_data.get('job_title').replace(' ', '_')}.md",
                mime="text/markdown",
                key=f"dl_tr_{app_data.get('_id')}"
            )
        else:
            if st.button("✨ Generate Full Tailored Resume", key=f"gen_tr_{app_data.get('_id')}"):
                with st.spinner("Rewriting your resume using Gemini..."):
                    tr_content = generate_tailored_resume(resume_text, jd_text, app_data.get("missing_keywords", []))
                    if tr_content:
                        if app_data.get("_id"):
                            try:
                                collection = get_mongo_collection()
                                collection.update_one({"_id": app_data["_id"]}, {"$set": {"tailored_resume": tr_content}})
                            except Exception as e:
                                st.warning(f"Failed to update MongoDB: {e}")
                                
                        app_data["tailored_resume"] = tr_content
                        if st.session_state["current_analysis"] is not None and st.session_state["current_analysis"].get("_id") == app_data.get("_id"):
                            st.session_state["current_analysis"]["tailored_resume"] = tr_content
                            
                        st.success("Tailored resume generated!")
                        st.rerun()

# Streamlit UI Configuration
st.set_page_config(page_title="AI Job Application Tracker", page_icon="🚀", layout="wide")

# Initialize session state for current active analysis
if "current_analysis" not in st.session_state:
    st.session_state["current_analysis"] = None

st.title("🚀 AI-Powered Job Application Tracker")
st.markdown("Upload your resume and paste a job description. The AI will parse your resume, compare it using semantic search, and provide a match score along with actionable suggestions.")

# Sidebar - History Tracking
st.sidebar.title("📚 Application History")
history = []
try:
    collection = get_mongo_collection()
    history = list(collection.find().sort("timestamp", -1))
except Exception as e:
    st.sidebar.warning("Unable to load history. Ensure MongoDB is running.")

app_options = ["🆕 New Analysis"]
if history:
    app_options += [f"{app.get('job_title')} @ {app.get('company')} ({app.get('score', 0)}%)" for app in history]

selected_option = st.sidebar.selectbox("Choose Application", app_options)

# If a past app is selected, clear current active analysis in state
if selected_option != "🆕 New Analysis":
    st.session_state["current_analysis"] = None

if selected_option == "🆕 New Analysis":
    # File Uploader and Inputs
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Resume Upload")
        resume_file = st.file_uploader("Upload your resume (PDF)", type=["pdf"])
        
    with col2:
        st.subheader("2. Job Details")
        job_title = st.text_input("Job Title")
        company = st.text_input("Company Name")
        jd_text = st.text_area("Paste the Job Description here", height=200)
        
    if st.button("Analyze Match", type="primary"):
        if resume_file and jd_text and job_title and company:
            with st.spinner("Analyzing resume and job description using Gemini and ChromaDB..."):
                resume_text = extract_text_from_pdf(resume_file)
                analysis = analyze_resume_jd(resume_text, jd_text)
                
                if analysis:
                    st.success("Analysis Complete!")
                    
                    # Save to MongoDB
                    record_id = None
                    try:
                        collection = get_mongo_collection()
                        record = {
                            "timestamp": datetime.now(),
                            "job_title": job_title,
                            "company": company,
                            "score": analysis.get("score"),
                            "matched_keywords": analysis.get("matched_keywords", []),
                            "missing_keywords": analysis.get("missing_keywords", []),
                            "suggestion": analysis.get("suggestion", ""),
                            "resume_text": resume_text,
                            "jd_text": jd_text,
                            "cover_letter": "",
                            "tailored_points": "",
                            "tailored_resume": ""
                        }
                        res = collection.insert_one(record)
                        record_id = res.inserted_id
                        st.toast("Result saved to MongoDB Application History!")
                    except Exception as e:
                        st.warning("Could not connect to MongoDB. Results won't be saved in history.")
                        st.toast(f"MongoDB Error: {e}")
                    
                    # Store in session state
                    st.session_state["current_analysis"] = {
                        "job_title": job_title,
                        "company": company,
                        "score": analysis.get("score"),
                        "matched_keywords": analysis.get("matched_keywords", []),
                        "missing_keywords": analysis.get("missing_keywords", []),
                        "suggestion": analysis.get("suggestion", ""),
                        "resume_text": resume_text,
                        "jd_text": jd_text,
                        "cover_letter": "",
                        "tailored_points": "",
                        "tailored_resume": "",
                        "_id": record_id
                    }
                    st.rerun()
        else:
            st.warning("Please provide all required fields: Resume, Job Title, Company, and Job Description.")

    if st.session_state["current_analysis"] is not None:
        display_results(st.session_state["current_analysis"])

else:
    # A past application is selected
    idx = app_options.index(selected_option) - 1
    selected_app = history[idx]
    display_results(selected_app, is_history=True)

