# 🔬 Smart Dataset Explorer

**AI-Powered Automated Data Analysis Tool**

Upload any CSV dataset and get instant, comprehensive analysis: data quality assessment, interactive visualizations, ML model recommendations, and AI-powered business insights — all in one place.

## ✨ Features

| Tab | What it does |
|-----|-------------|
| 📋 **Overview** | Dataset preview, metrics (rows/cols/memory/duplicates), data types, column statistics |
| 🔍 **Data Quality** | Missing value analysis, outlier detection (IQR + Z-score), duplicate detection, cleaning suggestions |
| 📊 **Charts** | Auto-generated histograms, box plots, scatter plots, bar/pie charts, correlation heatmap |
| 🤖 **ML** | Target column selection, problem type inference, model recommendations, feature importance |
| 🧠 **AI Insights** | Gemini-powered business insights, dataset Q&A, downloadable PDF report |

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API Key (Optional — for AI Insights)

Create a `.env` file in the project root:

```bash
GOOGLE_API_KEY=your_gemini_api_key_here
```

You can get a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

### 3. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

## 📁 Project Structure

```
Smart-Dataset-Explorer/
├── app.py                  # Main Streamlit entrypoint
├── frontend/               # UI components (Streamlit pages)
│   ├── sidebar.py          # File upload & dataset selection
│   ├── tabs/               # Tab pages (overview, quality, charts, ml, ai)
│   └── styles/custom.css   # Premium dark theme
├── backend/                # Pure computation (no Streamlit imports)
│   ├── preprocessing.py    # CSV parsing, overview, cleaning
│   ├── visualization.py    # Plotly chart builders
│   ├── outliers.py         # IQR + Z-score detection
│   ├── correlation.py      # Correlation analysis
│   ├── model_selector.py   # ML recommendations & training
│   ├── insights.py         # Gemini API integration
│   └── report_generator.py # PDF report (FPDF2)
└── sample_datasets/        # Demo CSVs (Titanic, Sales)
```

## 🛠️ Tech Stack

- **Frontend**: Streamlit
- **Data**: pandas, numpy, scipy
- **Visualization**: Plotly (interactive, dark theme)
- **ML**: scikit-learn (Random Forest, Logistic/Linear Regression, Decision Trees)
- **AI**: Google Gemini (gemini-2.5-flash) via `google-genai` SDK
- **PDF**: FPDF2

## 🔒 Privacy

AI insights are generated from **pre-computed summary statistics only** — your raw data is never sent to the API.

## 📄 License

MIT
