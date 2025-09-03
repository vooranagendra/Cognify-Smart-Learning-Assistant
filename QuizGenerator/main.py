import os
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load Gemini API key from .env file
load_dotenv()

# Create prompt that forces Gemini to return clean JSON
prompt = PromptTemplate(
    template="""
You are a quiz generator.

Task: Generate a quiz on the topic "{topic}".

Requirements:
- Output ONLY valid JSON array
- Each element must follow this format:
  {{
    "question": "Question text?",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "answer": "Correct Option"
  }}

- Generate exactly 5 questions.
- Do NOT include explanations or markdown — only JSON.
-Do not even add json string extra I directly questions and answers only
- You should not return '''json[]''' , you should return '''[]''' format
"""
)

# LangChain pipeline
LLM = GoogleGenerativeAI(model="gemini-2.0-flash")
parser = StrOutputParser()
chain = prompt | LLM | parser

# Streamlit config
st.set_page_config(page_title="AI Quiz Generator", layout="centered")
st.title("🧠 AI Quiz Generator with Gemini")

# Session state
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "score_shown" not in st.session_state:
    st.session_state.score_shown = False

# Topic input
topic = st.text_input("Enter a topic to generate quiz questions:")

# Generate button
if st.button("Generate Quiz"):
    if topic.strip() == "":
        st.warning("Please enter a topic.")
    else:
        try:
            raw_output = chain.invoke({"topic": topic})
            st.text_area("🪵 Gemini's Raw Output (for debugging)", raw_output, height=200)
            print(raw_output[:4])
            if raw_output[3:7]=='json':
                raw_output=raw_output[:3]+raw_output[7:]
                st.text_area("🪵 Gemini's Raw Output (for debugging)", raw_output, height=200)

            try:
                quiz = json.loads(raw_output)
                if not isinstance(quiz, list) or len(quiz) == 0:
                    st.error("❌ Gemini did not return a list of questions.")
                    st.stop()
                st.session_state.quiz = quiz
                st.session_state.score_shown = False
            except json.JSONDecodeError:
                st.error("❌ Failed to parse JSON. Try again or rephrase topic.")
                st.stop()

        except Exception as e:
            st.error(f"❌ Failed to generate quiz: {e}")

# Show quiz if available
if st.session_state.quiz:
    st.markdown("### 📋 Quiz")
    answers = []

    for i, q in enumerate(st.session_state.quiz):
        st.subheader(f"Q{i+1}: {q['question']}")
        ans = st.radio("Select your answer:", q["options"], key=f"q_{i}")
        answers.append(ans)

    if st.button("Submit Answers"):
        score = 0
        feedback = []
        for i, (user_ans, q) in enumerate(zip(answers, st.session_state.quiz)):
            correct = q["answer"]
            if user_ans == correct:
                score += 1
                feedback.append(f"**Q{i+1}: Correct ✅**")
            else:
                feedback.append(f"**Q{i+1}: Incorrect ❌ — Correct Answer: `{correct}`**")

        st.session_state.score_shown = True
        st.markdown("---")
        st.subheader(f"🎯 Your Score: {score} / {len(st.session_state.quiz)}")
        for f in feedback:
            st.markdown(f)
