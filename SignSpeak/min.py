from flask import Flask  # FIXED: Capital F in Flask
app = Flask(__name__)

@app.route('/')
def home():
    return "Gesture Recognition Dashboard - WORKING!"

if __name__ == '__main__':  # FIXED: Double underscores
    print("✅ Starting Flask...")
    print("🌐 Open: http://localhost:5000")  # FIXED: Correct print syntax
    app.run(host='0.0.0.0', port=5000, debug=True)