PDF-Constrained Chatbot
Simple local setup for a PDF chatbot that answers only from uploaded PDF content.

Backend
cd backend
python3 -m pip install -r requirements.txt
cp .env.example .env
Add your Groq API key to backend/.env:

GROQ_API_KEY=gsk_your_key_here
GROQ_MODEL=llama-3.1-8b-instant
Run the backend:

python3 -m uvicorn main:app --host 127.0.0.1 --port 8000
Render Deployment
Set the Python version to 3.11 with the committed .python-version file.

If your Render service uses the repository root as its root directory:

# Build command
pip install -r requirements.txt

# Start command
uvicorn main:app --host 0.0.0.0 --port $PORT
If your Render service root directory is backend:

# Build command
pip install -r requirements.txt

# Start command
uvicorn main:app --host 0.0.0.0 --port $PORT
Add GROQ_API_KEY in Render's environment variables.

Frontend
cd frontend
npm install
npm run dev
Open http://127.0.0.1:3000.

API Flow
POST /upload accepts a PDF file and returns a pdf_id.
POST /chat accepts pdf_id and question.
The backend retrieves relevant PDF chunks and sends only those chunks to Groq with a strict PDF-constrained prompt.
