# 🎬 StreamSense — Content-Based Movie Recommendation System

Discover movies that actually match your taste.

StreamSense is a content-based movie recommendation system that suggests films based on similarity in genres, keywords, cast, and storyline. Instead of relying on ratings or popularity, it focuses on what makes a movie *feel* similar.

---

## 🚀 Features

* 🎯 Content-based recommendations (no random trending nonsense)
* ⚡ Fast similarity search using cosine similarity
* 🎨 Clean and modern UI
* 🔍 Smart movie selection with search
* 💡 Minimal, distraction-free experience

---

## 🧠 How It Works

1. Movie dataset is processed and cleaned
2. Important features like genres, keywords, cast, and overview are combined
3. Text data is converted into vectors using NLP techniques
4. Cosine similarity is used to find similar movies
5. When a user selects a movie, the system recommends the most similar ones

---

## 🛠️ Tech Stack

* **Frontend:** HTML, CSS, JavaScript
* **Backend:** Flask
* **Machine Learning:** Scikit-learn, Pandas, NumPy
* **Data Processing:** NLP techniques (CountVectorizer)

---

## 📁 Project Structure

```
├── app.py                  # Main Flask app
├── model.py                # Model creation logic
├── templates/              # HTML templates
├── tmdb_5000_movies.csv    # Movie dataset
├── tmdb_5000_credits.csv   # Credits dataset
├── requirements.txt        # Dependencies
├── .gitignore              # Ignored files
```

---

## ⚙️ Setup Instructions

1. Clone the repository

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Install dependencies

```bash
pip install -r requirements.txt
```

3. Run the application

```bash
python app.py
```

4. Open in browser

```
http://127.0.0.1:5000/
```

---

## 📌 Note on Model Files

Large files like `.pkl` are not included in this repository.

You can:

* Generate them using the provided scripts
* Or load them from external storage (recommended for deployment)

---



## 🎯 Future Improvements

* 🎬 Add real movie posters using TMDb API
* ⭐ Add ratings and reviews
* 🔐 User login & personalized recommendations
* 📊 Hybrid recommendation system

---





## ⭐ If you like this project

Give it a star. It helps more than you think.
