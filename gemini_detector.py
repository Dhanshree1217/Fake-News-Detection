try:
    from google import genai
    USE_NEW_SDK = True
except ImportError:
    import google.generativeai as genai
    USE_NEW_SDK = False


class GeminiNewsDetector:
    def __init__(self, api_key):
        if USE_NEW_SDK:
            self.client = genai.Client(api_key=api_key)
        else:
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-pro')

    def detect_fake_news(self, text):
        prompt = f"""Analyze this news and determine if it's REAL or FAKE.
Reply in this exact format:
RESULT: REAL or FAKE
CONFIDENCE: (0-100)
REASON: (one line reason)

News: {text}"""
        try:
            if USE_NEW_SDK:
                response = self.client.models.generate_content(
                    model='gemini-2.0-flash', contents=prompt
                )
            else:
                response = self.model.generate_content(prompt)

            lines = response.text.strip().split('\n')
            result, confidence, reason = "UNKNOWN", 50, "Unable to analyze"
            for line in lines:
                if line.startswith("RESULT:"):
                    result = line.split(":", 1)[1].strip().upper()
                elif line.startswith("CONFIDENCE:"):
                    confidence = int(''.join(filter(str.isdigit, line.split(":", 1)[1])))
                elif line.startswith("REASON:"):
                    reason = line.split(":", 1)[1].strip()
            return result, confidence, reason
        except Exception as e:
            raise Exception(f"Gemini API error: {e}")
