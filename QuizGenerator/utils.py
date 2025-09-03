import os
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# LangChain setup
prompt = PromptTemplate(
    template="""
You are a quiz generator.

Generate exactly 5 multiple-choice questions on the topic: "{topic}".

Each question must follow this format:
{{
  "question": "Text of the question",
  "options": ["Option A", "Option B", "Option C", "Option D"],
  "answer": "Correct Option"
}}

Respond ONLY with a valid JSON array like:
[
  {{
    "question": "...",
    "options": [...],
    "answer": "..."
  }},
  ...
]
No explanations, no markdown. Just the JSON.
"""
)

LLM = GoogleGenerativeAI(model="gemini-2.0-flash")
parser = StrOutputParser()
chain = prompt | LLM | parser

st.set_page_config(page_title="AI Quiz Generator", layout="centered")
st.title("🧠 AI Quiz Generator with Gemini")

# Initialize session state
if "quiz" not in st.session_state:
    st.session_state.quiz = None
if "score_shown" not in st.session_state:
    st.session_state.score_shown = False

topic = st.text_input("Enter a topic to generate quiz questions:")

def try_parse_quiz(raw):
    try:
        print(raw)
        raw='''[{}]'''
        parsed = json.loads(raw)
        print(isinstance(parsed, list))
        print(all("question" in q and "options" in q and "answer" in q for q in parsed))
        if isinstance(parsed, list) and all("question" in q and "options" in q and "answer" in q for q in parsed):
            return parsed
        else:
            return None
    except Exception as e:
        return None

if st.button("Generate Quiz"):
    if topic.strip() == "":
        st.warning("Please enter a valid topic.")
    else:
        try:
            raw_output = chain.invoke({"topic": topic})
            st.text_area("🪵 Raw Gemini Output", raw_output, height=200)
            raw_output="'''"+raw_output[3:-4]+"'''"
            if raw_output[3:7]=='json':
                raw_output=raw_output[:3]+raw_output[7:]
                st.text_area("🪵 Gemini's Raw Output (for debugging)", raw_output, height=200)

            quiz = try_parse_quiz(raw_output)
            if quiz:
                st.session_state.quiz = quiz
                st.session_state.score_shown = False
            else:
                st.error("Gemini returned output that isn't valid quiz JSON. Try a different topic.")

        except Exception as e:
            st.error(f"Failed to generate quiz: {e}")

# Render quiz
if st.session_state.quiz:
    st.markdown("### 📋 Quiz")
    user_answers = []
    for i, q in enumerate(st.session_state.quiz):
        st.subheader(f"Q{i+1}: {q['question']}")
        ans = st.radio("Select your answer:", q["options"], key=f"q_{i}")
        user_answers.append(ans)

    if st.button("Submit Answers"):
        score = 0
        for i, (user_ans, q) in enumerate(zip(user_answers, st.session_state.quiz)):
            correct = q["answer"]
            if user_ans == correct:
                score += 1
                st.success(f"Q{i+1}: Correct ✅")
            else:
                st.error(f"Q{i+1}: Incorrect ❌ — Correct: {correct}")

        st.subheader(f"🎯 Final Score: {score} / {len(st.session_state.quiz)}")
        st.session_state.score_shown = True
