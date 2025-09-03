import os
import re
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_google_genai import ChatGoogleGenerativeAI

def get_video_id(url: str) -> str | None:
    """
    Extracts the YouTube video ID from various URL formats.
    """
    # Standard watch URL: https://www.youtube.com/watch?v=VIDEO_ID
    match = re.search(r"watch\?v=([^&]+)", url)
    if match:
        return match.group(1)
    
    # Shortened youtu.be URL: https://youtu.be/VIDEO_ID
    match = re.search(r"youtu\.be/([^?]+)", url)
    if match:
        return match.group(1)
        
    return None

def get_transcript(video_id: str) -> str | None:
    """
    Fetches the transcript for a given YouTube video ID.
    Returns the transcript as a single string or None if it fails.
    """
    print(f"\n⏳ Fetching transcript for video ID: {video_id}...")
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        transcript = " ".join([item['text'] for item in transcript_list])
        print("✅ Transcript fetched successfully.")
        return transcript
    except TranscriptsDisabled:
        print(f"🔴 Error: Transcripts are disabled for the video with ID: {video_id}.")
        return None
    except Exception as e:
        print(f"🔴 An error occurred while fetching the transcript: {e}")
        return None

def generate_summary(llm: ChatGoogleGenerativeAI, transcript: str) -> str | None:
    """
    Generates a summary of the transcript using the provided LangChain LLM.
    """
    print("⏳ Generating summary with Gemini...")
    
    prompt = f"""
    You are an expert in summarizing YouTube videos. 
    Your task is to provide a concise and informative summary of the following video transcript.
    Focus on the main points, key takeaways, and any important conclusions.
    Present the summary in clear, easy-to-read bullet points.

    TRANSCRIPT:
    "{transcript}"
    """
    
    try:
        response = llm.invoke(prompt)
        print("✅ Summary generated successfully.")
        return response.content
    except Exception as e:
        print(f"🔴 An error occurred during summary generation: {e}")
        return None

def generate_quiz(llm: ChatGoogleGenerativeAI, text_content: str) -> str | None:
    """
    Generates a multiple-choice quiz based on the provided text using the LangChain LLM.
    """
    print("⏳ Generating quiz with Gemini...")
    
    prompt = f"""
    You are an expert quiz creator.
    Based on the following text, create a 5-question multiple-choice quiz to test understanding.
    For each question, provide 4 options (A, B, C, D).
    After the options, clearly state the correct answer in the format "Answer: [Correct Letter]".
    
    TEXT:
    "{text_content}"
    """
    
    try:
        response = llm.invoke(prompt)
        print("✅ Quiz generated successfully.")
        return response.content
    except Exception as e:
        print(f"🔴 An error occurred during quiz generation: {e}")
        return None

def main():
    """
    Main function to run the YouTube Summarizer and Quiz Generator.
    """
    # Load environment variables and configure the API key
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        print("🔴 Error: GOOGLE_API_KEY not found in .env file.")
        return

    print("✅ Google API key loaded successfully.")
    
    # Initialize the LangChain model
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=os.environ["GOOGLE_API_KEY"]
        )
    except Exception as e:
        print(f"🔴 Error initializing the model: {e}")
        return
    
    # Get user input and process the video
    youtube_url = input("\n🔗 Enter the YouTube video URL: ")
    video_id = get_video_id(youtube_url)
    
    if not video_id:
        print("🔴 Error: Invalid YouTube URL provided.")
        return

    transcript = get_transcript(video_id)
    
    if transcript:
        # Generate Summary
        summary = generate_summary(llm, transcript)
        if summary:
            print("\n" + "="*50)
            print("🎬 VIDEO SUMMARY")
            print("="*50)
            print(summary)
        
        # Generate Quiz
        # Use the summary to create a more focused quiz
        text_for_quiz = summary if summary else transcript
        quiz = generate_quiz(llm, text_for_quiz)
        if quiz:
            print("\n" + "="*50)
            print("🧠 QUIZ TIME!")
            print("="*50)
            print(quiz)

if __name__ == "__main__":
    main()