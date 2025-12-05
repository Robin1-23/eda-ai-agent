import os
import io
import asyncio
import tempfile
import traceback
import base64

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import chainlit as cl
from PIL import Image

from openai import AsyncOpenAI

# ---------------- OpenAI Setup ----------------

# Use any chat model that supports vision (if you want vision on charts)
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"

client = None
OPENAI_AVAILABLE = False

api_key = os.getenv("OPENAI_API_KEY")
if api_key:
    client = AsyncOpenAI(api_key=api_key)
    OPENAI_AVAILABLE = True
else:
    print("OPENAI_API_KEY not configured. AI features will be disabled.")


# ---------------- Utility Functions ----------------

def save_fig(fig) -> str:
    """Save a matplotlib figure to a temporary PNG and return its path."""
    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(f.name, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return f.name


def df_info_string(df: pd.DataFrame, max_rows: int = 5) -> str:
    """Create a markdown string summarizing schema, head, and missing values."""
    buf = io.StringIO()
    df.info(buf=buf)
    schema = buf.getvalue()

    # Markdown table (fallback if tabulate is missing)
    try:
        head = df.head(max_rows).to_markdown(index=False)
    except Exception:
        head = df.head(max_rows).to_string(index=False)

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    missing_info = "No missing values." if missing.empty else str(missing)

    return (
        f"### Schema:\n"
        f"```\n{schema}\n```\n"
        f"### Head:\n```\n{head}\n```\n"
        f"### Missing Values:\n"
        f"```\n{missing_info}\n```"
    )


# ---------------- AI Text Analysis ----------------

async def ai_text_analysis(prompt_type: str, df_context: str) -> str:
    """
    prompt_type: "plan" or "final"
    df_context: string with schema/head/missing info
    """
    if not OPENAI_AVAILABLE or client is None:
        return "OpenAI API key not configured or model not available."

    prompts = {
        "plan": (
            "You are a data analysis expert.\n"
            "Given the following dataframe summary, propose a concise data analysis plan "
            "with bullet points (EDA steps, key questions, and possible models if relevant):\n\n"
            f"{df_context}\n"
        ),
        "final": (
            "You are a data analyst.\n"
            "Given the following dataframe summary and assuming the suggested EDA "
            "and visualizations have been explored, summarize the key potential insights "
            "and recommendations:\n\n"
            f"{df_context}\n"
        ),
    }

    prompt = prompts.get(prompt_type)
    if not prompt:
        return f"Unknown prompt_type: {prompt_type}"

    try:
        resp = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert data analyst who writes concise, clear markdown.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.3,
            max_tokens=500,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"Error during AI analysis: {str(e)}"


# ---------------- AI Vision Analysis (Charts) ----------------

async def ai_vision_analysis(img_paths):
    """
    img_paths: list of (title, file_path) for PNG charts.
    Uses OpenAI vision to comment on each chart.
    """
    if not OPENAI_AVAILABLE or client is None:
        return "OpenAI API key not configured or model not available."

    results = []

    for title, path in img_paths:
        try:
            # Read image and encode as base64
            with open(path, "rb") as f:
                b64_img = base64.b64encode(f.read()).decode("utf-8")
            img_url = f"data:image/png;base64,{b64_img}"

            user_content = [
                {
                    "type": "text",
                    "text": (
                        "Analyze this data visualization and provide clear insights.\n"
                        f"Title: {title}\n"
                        "- Describe the main patterns, trends, or relationships.\n"
                        "- Point out any anomalies or interesting points.\n"
                        "- Suggest 2–3 follow-up questions or analyses."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": img_url},
                },
            ]

            resp = await client.chat.completions.create(
                model=OPENAI_MODEL,  # ensure this supports vision
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert data visualization analyst.",
                    },
                    {
                        "role": "user",
                        "content": user_content,
                    },
                ],
                temperature=0.3,
                max_tokens=500,
            )

            text = resp.choices[0].message.content.strip()
            results.append(f"### Analysis of {title}:\n{text}")

        except Exception as e:
            results.append(f"### Analysis of {title}:\nError: {str(e)}")

    return "\n\n".join(results)


# ---------------- Visualization Generation ----------------

def generate_visuals(df: pd.DataFrame):
    """
    Generate a set of basic visualizations:
    - Correlation heatmap (if >1 numeric)
    - Pairplot (if >=3 numeric)
    - Histograms of up to 3 numeric columns
    - Bar chart for first low-cardinality categorical column
    - Pie chart for second low-cardinality categorical column

    Returns (visualizations, saved_files)
    where visualizations = [(title, path), ...]
    """
    visualizations = []
    saved_files = []

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [
        col
        for col in df.select_dtypes(include=["object", "category"]).columns
        if 1 < df[col].nunique() <= 10
    ]

    try:
        # ---------- Numeric Visuals ----------
        if len(numeric_cols) > 1:
            # Correlation heatmap
            fig, ax = plt.subplots(figsize=(10, 8))
            corr = df[numeric_cols].corr()
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            ax.set_title("Correlation Heatmap")
            path = save_fig(fig)
            visualizations.append(("Correlation Heatmap", path))
            saved_files.append(path)

            # Pairplot for up to 5 numeric cols (if enough)
            if len(numeric_cols) >= 3:
                sns.set(style="ticks")
                pairplot = sns.pairplot(df[numeric_cols[:5]].dropna())
                fig = pairplot.fig
                path = save_fig(fig)
                visualizations.append(("Pairplot of Numeric Features", path))
                saved_files.append(path)

            # Histograms for first 3 numeric columns
            for col in numeric_cols[:3]:
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.histplot(df[col].dropna(), kde=True, ax=ax)
                ax.set_title(f"Distribution of {col}")
                path = save_fig(fig)
                visualizations.append((f"Distribution of {col}", path))
                saved_files.append(path)

        # ---------- Categorical Visuals (Bar + Pie) ----------
        if categorical_cols:
            # Bar chart of category counts for first categorical col
            cat = categorical_cols[0]
            vc = df[cat].value_counts().head(10)

            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(x=vc.index, y=vc.values, ax=ax)
            ax.set_title(f"Category Counts (Bar) - {cat}")
            ax.set_xlabel(cat)
            ax.set_ylabel("Count")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            plt.tight_layout()
            path = save_fig(fig)
            visualizations.append((f"Bar Chart of {cat}", path))
            saved_files.append(path)

        if len(categorical_cols) > 1:
            # Pie chart of category distribution for second categorical col
            cat2 = categorical_cols[1]
            vc2 = df[cat2].value_counts().head(6)

            fig, ax = plt.subplots(figsize=(6, 6))
            ax.pie(vc2.values, labels=vc2.index, autopct="%1.1f%%", startangle=140)
            ax.set_title(f"Category Distribution (Pie) - {cat2}")
            plt.tight_layout()
            path = save_fig(fig)
            visualizations.append((f"Pie Chart of {cat2}", path))
            saved_files.append(path)

    except Exception as e:
        print("Error generating visualizations:", e)
        plt.close("all")

    return visualizations, saved_files


# ---------------- Cleanup ----------------

async def cleanup(files):
    for f in files:
        try:
            os.remove(f)
        except Exception as e:
            print(f"Error deleting file {f}: {e}")


# ---------------- Chainlit App ----------------

@cl.on_chat_start
async def start():
    await cl.Message(
        content="Hello! 👋 Upload a CSV file to start exploratory data analysis with AI assistance."
    ).send()

    files = await cl.AskFileMessage(
        content="Please upload your CSV file for analysis.",
        accept=["text/csv"],
    ).send()

    if not files:
        await cl.Message(content="No file uploaded. Please try again.").send()
        return

    processing_msg = cl.Message(content="Processing your file, please wait...")
    await processing_msg.send()

    saved_files = []

    try:
        file = files[0]

        # Handle both possible Chainlit file APIs (content / path)
        if hasattr(file, "content") and file.content is not None:
            content = file.content.decode("utf-8", errors="replace")
            df = pd.read_csv(io.StringIO(content))
        elif hasattr(file, "path") and file.path is not None:
            df = pd.read_csv(file.path)
        else:
            raise AttributeError("Uploaded file has neither 'content' nor 'path' attribute.")

        if df.empty:
            processing_msg.content = (
                "The uploaded CSV file is empty. Please upload a valid file."
            )
            await processing_msg.update()
            return

        # Store dataframe in session
        cl.user_session.set("dataframe", df)

        # Basic info
        info = df_info_string(df)
        await cl.Message(content=info).send()

        # AI suggested analysis plan
        if OPENAI_AVAILABLE:
            plan = await ai_text_analysis("plan", info)
            await cl.Message(
                content=f"### Suggested Data Analysis Plan (AI):\n{plan}"
            ).send()
        else:
            await cl.Message(
                content="⚠️ OpenAI is not configured, skipping AI text analysis."
            ).send()

        # Visualizations (now includes bar + pie charts)
        visuals, saved_files = generate_visuals(df)
        for title, path in visuals:
            await cl.Message(
                content=f"### {title}",
                elements=[cl.Image(name=title, path=path)],
            ).send()

        # AI insights on visualizations
        if OPENAI_AVAILABLE and visuals:
            ai_insights = await ai_vision_analysis(visuals)
            await cl.Message(
                content=f"### AI Insights on Visualizations:\n{ai_insights}"
            ).send()

            final = await ai_text_analysis("final", info)
            await cl.Message(content=f"### Final Summary by AI:\n{final}").send()

        processing_msg.content = "✅ Processing complete. Thank you!"
        await processing_msg.update()

    except Exception as e:
        error_trace = traceback.format_exc()
        processing_msg.content = (
            f"An error occurred during processing:\n{str(e)}\n\n```python\n{error_trace}\n```"
        )
        await processing_msg.update()
    finally:
        # Clean up temp files (charts)
        await cleanup(saved_files)
