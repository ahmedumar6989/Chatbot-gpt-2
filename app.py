from flask import Flask, render_template, request, jsonify
from transformers import pipeline

app = Flask(__name__)

print("Loading GPT-2 model...")

chatbot = pipeline(
    "text-generation",
    model="gpt2"
)

print("Model loaded successfully!")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():

    user_message = request.json["message"]

    response = chatbot(
        user_message,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.8,
        top_p=0.9
    )

    generated_text = response[0]["generated_text"]

    reply = generated_text.replace(user_message, "").strip()

    return jsonify({
        "response": reply
    })


if __name__ == "__main__":
    app.run(debug=True)