"""
report_generator.py — PDF report assembly using FPDF2.

Generates a multi-page PDF report bundling dataset summary,
data quality, key charts, correlations, and AI insights.
"""

import io
import tempfile
import os
import re
from datetime import datetime
from fpdf import FPDF


def sanitize_text(text: str) -> str:
    """
    Replace non-Latin-1 characters with clean ASCII equivalents.
    Prevents FPDF Exception: character '—' not in latin-1.
    """
    if not text:
        return ""

    replacements = {
        "—": "-",
        "–": "-",
        "•": "*",
        "…": "...",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "🚀": "",
        "🤖": "",
        "🧠": "",
        "📊": "",
        "📋": "",
        "🔍": "",
        "📄": "",
        "✅": "[OK]",
        "⚠️": "[WARN]",
        "❌": "[ERR]",
        "🔴": "[HIGH]",
        "🟡": "[MED]",
        "🟢": "[LOW]",
        "⚪": "[INFO]",
    }

    for char, replacement in replacements.items():
        text = text.replace(char, replacement)

    # Encode to latin-1 replacing any remaining unknown chars
    return text.encode("latin-1", errors="replace").decode("latin-1")


class DatasetReport(FPDF):
    """Custom PDF report class with consistent styling."""

    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=20)

    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(108, 99, 255)
        self.cell(0, 8, "Smart Dataset Explorer - Analysis Report", align="L")
        self.set_text_color(150, 150, 150)
        self.cell(0, 8, datetime.now().strftime("%Y-%m-%d %H:%M"), align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(108, 99, 255)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    def section_title(self, title: str):
        self.ln(5)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(40, 40, 80)
        self.cell(0, 10, sanitize_text(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(108, 99, 255)
        self.line(10, self.get_y(), 80, self.get_y())
        self.ln(5)

    def subsection_title(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(60, 60, 100)
        self.cell(0, 8, sanitize_text(title), new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(50, 50, 50)
        clean = sanitize_text(text)
        self.multi_cell(0, 6, clean)
        self.ln(3)

    def key_value(self, key: str, value: str):
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(70, 70, 70)
        self.cell(60, 7, f"{sanitize_text(key)}:")
        self.set_font("Helvetica", "", 10)
        self.set_text_color(40, 40, 40)
        self.cell(0, 7, sanitize_text(str(value)), new_x="LMARGIN", new_y="NEXT")

    def add_table(self, headers: list, data: list, col_widths: list = None):
        """Add a simple table to the PDF."""
        if col_widths is None:
            col_widths = [190 / len(headers)] * len(headers)

        # Header
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(108, 99, 255)
        self.set_text_color(255, 255, 255)
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 8, sanitize_text(str(header)), border=1, fill=True, align="C")
        self.ln()

        # Data rows
        self.set_font("Helvetica", "", 8)
        self.set_text_color(50, 50, 50)
        fill = False
        for row in data[:50]:  # Limit to 50 rows
            if fill:
                self.set_fill_color(240, 240, 250)
            else:
                self.set_fill_color(255, 255, 255)
            for i, cell_val in enumerate(row):
                text = sanitize_text(str(cell_val))[:30]  # Truncate long values
                self.cell(col_widths[i], 7, text, border=1, fill=True, align="C")
            self.ln()
            fill = not fill


def generate_pdf_report(
    overview: dict,
    missing_df=None,
    outlier_df=None,
    top_correlations=None,
    cleaning_suggestions: list = None,
    ai_insights: str = None,
    source_name: str = "Dataset",
) -> bytes:
    """
    Generate a comprehensive PDF report.
    
    Returns PDF file content as bytes.
    """
    pdf = DatasetReport()
    pdf.alias_nb_pages()

    # ─── Cover / Title Page ───────────────────────────────────────
    pdf.add_page()
    pdf.ln(30)
    pdf.set_font("Helvetica", "B", 28)
    pdf.set_text_color(108, 99, 255)
    pdf.cell(0, 15, "Smart Dataset Explorer", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 16)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 10, "Automated Analysis Report", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(60, 60, 60)
    pdf.cell(0, 10, sanitize_text(f"Dataset: {source_name}"), align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%B %d, %Y at %H:%M')}", align="C",
             new_x="LMARGIN", new_y="NEXT")

    # ─── Dataset Overview ─────────────────────────────────────────
    pdf.add_page()
    pdf.section_title("1. Dataset Overview")

    pdf.key_value("Total Rows", f"{overview.get('rows', 'N/A'):,}")
    pdf.key_value("Total Columns", str(overview.get('cols', 'N/A')))
    pdf.key_value("Memory Usage", f"{overview.get('memory_mb', 'N/A')} MB")
    pdf.key_value("Duplicate Rows", f"{overview.get('duplicate_count', 'N/A'):,}")
    pdf.key_value("Missing Values", f"{overview.get('missing_pct', 'N/A')}%")
    pdf.key_value("Numeric Columns", str(len(overview.get('numeric_cols', []))))
    pdf.key_value("Categorical Columns", str(len(overview.get('categorical_cols', []))))
    pdf.key_value("Datetime Columns", str(len(overview.get('datetime_cols', []))))

    # ─── Data Quality ─────────────────────────────────────────────
    if missing_df is not None and not missing_df.empty:
        pdf.section_title("2. Data Quality - Missing Values")

        missing_with_issues = missing_df[missing_df["Missing Count"] > 0]
        if not missing_with_issues.empty:
            headers = ["Column", "Missing", "Missing %", "Recommendation"]
            data = []
            for _, row in missing_with_issues.iterrows():
                data.append([
                    str(row["Column"]),
                    str(row["Missing Count"]),
                    f"{row['Missing %']}%",
                    str(row.get("Recommendation", ""))[:25],
                ])
            col_widths = [50, 30, 30, 80]
            pdf.add_table(headers, data, col_widths)
        else:
            pdf.body_text("No missing values detected. Dataset is complete.")

    # ─── Outliers ─────────────────────────────────────────────────
    if outlier_df is not None and not outlier_df.empty:
        pdf.section_title("3. Outlier Detection")

        headers = ["Column", "IQR Outliers", "IQR %", "Z-Score Outliers", "Severity"]
        data = []
        for _, row in outlier_df.iterrows():
            data.append([
                str(row["Column"]),
                str(row["IQR Outliers"]),
                f"{row['IQR %']}%",
                str(row["Z-Score Outliers"]),
                str(row["Severity"]),
            ])
        col_widths = [45, 35, 25, 45, 40]
        pdf.add_table(headers, data, col_widths)

    # ─── Correlations ─────────────────────────────────────────────
    if top_correlations is not None and not top_correlations.empty:
        pdf.section_title("4. Top Correlations")

        headers = ["Feature 1", "Feature 2", "Correlation", "Strength"]
        data = []
        for _, row in top_correlations.iterrows():
            data.append([
                str(row["Feature 1"]),
                str(row["Feature 2"]),
                str(row["Correlation"]),
                str(row["Strength"]),
            ])
        col_widths = [50, 50, 40, 50]
        pdf.add_table(headers, data, col_widths)

    # ─── Cleaning Suggestions ─────────────────────────────────────
    if cleaning_suggestions:
        pdf.section_title("5. Cleaning Suggestions")
        for sug in cleaning_suggestions[:20]:
            pdf.body_text(f"[{sug.get('severity', 'low').upper()}] {sug.get('description', '')}")

    # ─── AI Insights ──────────────────────────────────────────────
    if ai_insights:
        pdf.add_page()
        pdf.section_title("6. AI-Generated Business Insights")
        clean_text = sanitize_text(ai_insights)
        clean_text = clean_text.replace("**", "").replace("##", "").replace("#", "").replace("```", "").replace("`", "")
        pdf.body_text(clean_text)

    # ─── Output Bytes ──────────────────────────────────────────────
    return bytes(pdf.output())
