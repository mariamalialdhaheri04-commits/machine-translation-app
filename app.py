import os

from flask import Flask, jsonify, render_template, request
from inference import Translator

app = Flask(__name__)

translator = Translator()

@app.route("/", methods=["GET", "POST"])
def index():
    translation = None
    error = None
    english_text = ""

    if request.method == "POST":
        english_text = request.form.get("english_text", "").strip()

        try:
            translation = translator.translate(english_text)
        except ValueError as exc:
            error = str(exc)
        except Exception:
            app.logger.exception("Translation failed")
            error = "An unexpected error occurred."

    return render_template(
        "index.html",
        translation=translation,
        error=error,
        english_text=english_text,
    )

@app.route("/health")
def health():
    return jsonify({"status": "healthy"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=5000)