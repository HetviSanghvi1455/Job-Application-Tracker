# AI-Powered Job Application Tracker

An intelligent job application tracker that uses Google Gemini, LangChain, ChromaDB, and Streamlit to analyze your resume against job descriptions and provides actionable feedback.

## Features
- **Resume Parsing**: Extracts clean text from PDF resumes using `PyMuPDF`.
- **JD Keyword Extraction**: Uses LangChain and Google Gemini to pull required skills and tools.
- **Semantic Similarity Search**: Embeds and compares resume and JD using `ChromaDB`.
- **Intelligent Scoring**: Returns a match percentage, identifies matched/missing keywords with priorities, and gives a specific improvement suggestion via Google Gemini.
- **Tracking & History**: Automatically saves analysis results to `MongoDB` so you can review your past applications.

## Prerequisites
- Python 3.9+
- MongoDB instance (local or Atlas)
- Google Gemini API Key

## Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables**
   Create a `.env` file in the root directory (you can copy `.env.example`):
   ```
   GOOGLE_API_KEY=your_google_gemini_api_key
   MONGO_URI=mongodb://localhost:27017/  # or your MongoDB Atlas URI
   ```

3. **Run the Application**
   ```bash
   streamlit run app.py
   ```

## Usage
1. Upload your resume (PDF).
2. Enter the Job Title, Company Name, and paste the Job Description.
3. Click **Analyze Match**.
4. View your Match Score, Keyword Analysis, and Suggestions.
5. Access your application history from the sidebar.
