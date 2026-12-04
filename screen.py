import argparse
import os
import random
import smtplib
import sys
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from google import genai
from google.genai.errors import APIError  # type: ignore

MODELS = ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
MODEL = "gemini-3.5-flash-lite"

def send_email(receiver_email, subject, body):
    print("sending email")
    sender_email = "nataliagutanu13@gmail.com"
    sender_password = os.environ["GMAIL_APP_PASSWORD"]

    message = MIMEMultipart()
    message["From"] = sender_email
    message["To"] = receiver_email
    message["Subject"] = subject

    message.attach(MIMEText(body, "plain"))

    with smtplib.SMTP("smtp.gmail.com", 587) as server:
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(message)

    print("Email sent successfully!")



def generate_with_retry(prompt: str, max_retries_per_model: int = 3) -> str:
    api_key = os.environ.get("GEMINI_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_KEY in your environment first.")

    client = genai.Client(api_key=api_key)
    try:
        for model in MODELS:
            print("here")
            delay = 1.0
            for attempt in range(1, max_retries_per_model + 1):
                try:
                    response = client.models.generate_content(
                        model=MODEL,
                        contents=prompt,
                    )
                    print("NG++++ prompt: ")
                    print(prompt)
                    print("NG+++++ response: ")
                    print(response)
                    
                    if "RELEVANT" in response.text:
                        # email me
                        send_email(receiver_email="natalia.gutanu@kcl.ac.uk", subject="Stay up to date: a new relevant article for your PhD", body=response.text)
                    elif "MAYBE" in response:
                        send_email(receiver_email="natalia.gutanu@kcl.ac.uk", subject="Stay up to date: Maybe this article is relevant for your PhD", body=response.text)

                    return response.text or ""
                except APIError as exc:
                    if exc.code == 503 and attempt < max_retries_per_model:
                        sleep_for = delay + random.uniform(0, 1)
                        print(
                            f"[{model}] 503 on attempt {attempt}; retrying in {sleep_for:.1f}s...",
                            file=sys.stderr,
                        )
                        time.sleep(sleep_for)
                        delay *= 2
                    elif exc.code == 503:
                        print(
                            f"[{model}] still returning 503; trying next model...",
                            file=sys.stderr,
                        )
                        break
                    else:
                        raise
        raise RuntimeError("All free-tier fallback models returned 503 UNAVAILABLE.")
    finally:
        client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a prompt to the Gemini API with free-tier 503 retry and fallback."
    )
    parser.add_argument(
        "prompt",
        help="Prompt text to send to Gemini (wrap multi-word prompts in quotes).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(generate_with_retry(args.prompt))