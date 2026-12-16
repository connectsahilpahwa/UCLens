"""Load the Excel use case tracker and provide search / filter helpers (no paid services)."""
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

SHEET = "Use Case Tracker"
SEARCH_COLS = ["Use Case ID", "Use Case Name", "Description (As-Is Process & Automation Scope)", "Business Unit",
               "Process Area", "Use Case Type", "Automation Platform", "Applications Used",
               "Key Technical Components (T-codes / OCR / AI)", "Compliance", "Geography", "Current Phase", "Process Owner"]
SHOW_COLS = ["Use Case ID", "Use Case Name", "Business Unit", "Use Case Type", "Current Phase", "Compliance", "Geography",
             "Process Owner", "Go-Live Date (Actual / Planned)", "FTE Saved", "Applications Used"]
DESC = "Description (As-Is Process & Automation Scope)"
TECH = "Key Technical Components (T-codes / OCR / AI)"


REQUIRED = list(dict.fromkeys(SEARCH_COLS + SHOW_COLS + ["Complexity", "FTE Saved"]))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw table (from Excel or SharePoint) into the layout the app expects."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "Use Case ID" not in df.columns:  # e.g. a SharePoint list without an ID column
        df.insert(0, "Use Case ID", [f"UC-{i + 1:03d}" for i in range(len(df))])
    for c in REQUIRED:
        if c not in df.columns:
            df[c] = ""
    ids = df["Use Case ID"]
    df = df[ids.notna() & (ids.astype(str).str.strip() != "")].copy()
    for c in df.columns:
        if "Date" in c:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%d-%b-%Y").fillna("")
    df["FTE Saved"] = pd.to_numeric(df["FTE Saved"], errors="coerce").round(2)
    return df.fillna("").reset_index(drop=True)


def load_data(source="data/usecases.xlsx") -> pd.DataFrame:
    """source: file path or uploaded file object. Header is on row 2 of the tracker sheet."""
    return clean(pd.read_excel(source, sheet_name=SHEET, header=1))


class UseCaseIndex:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        text = df.astype(str).agg(" | ".join, axis=1)
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
                                   token_pattern=r"(?u)\b[\w\.\-/&]{2,}\b")
        self.matrix = self.vec.fit_transform(text)

    def search(self, query: str, k: int = 5) -> pd.DataFrame:
        """Semantic-ish keyword search (TF-IDF, 1-2 grams). Exact IDs in the query are ranked first."""
        scores = linear_kernel(self.vec.transform([query]), self.matrix).ravel()
        ids = [i.upper() for i in re.findall(r"IA\.?\s?\d{3}", query, flags=re.I)]
        ids = [i.replace(" ", "") if "." in i else i[:2] + "." + i[2:] for i in ids]
        boost = self.df["Use Case ID"].astype(str).str.upper().isin(ids).to_numpy()
        scores = scores + boost * 10
        top = scores.argsort()[::-1][:k]
        out = self.df.iloc[top].copy()
        out.insert(0, "Match Score", scores[top].round(3))
        return out[out["Match Score"] > 0]

    def filter(self, **kw) -> pd.DataFrame:
        """kw maps column name -> text; case-insensitive 'contains' match on each."""
        d = self.df
        for col, val in kw.items():
            if val and col in d.columns:
                d = d[d[col].astype(str).str.contains(str(val), case=False, regex=False)]
        return d


def brief(row, desc_chars=380, question="") -> str:
    """One compact line per record; columns the question names are added so any column can be answered."""
    ql = question.lower()
    extra = [c for c in row.index if c not in SHOW_COLS + [DESC, TECH, "Match Score"]
             and (c in ("Process Area", "Trigger", "Remarks / Next Milestone")
                  or any(w in ql for w in re.findall(r"[a-z]{4,}", c.lower())))]
    more = "".join(f" | {c}: {row[c]}" for c in extra if str(row[c]) != "")
    return (f"{row['Use Case ID']} | {row['Use Case Name']} | BU: {row['Business Unit']} | Type: {row['Use Case Type']} | "
            f"Phase: {row['Current Phase']} | Compliance: {row['Compliance']} | Geo: {row['Geography']} | "
            f"Owner: {row['Process Owner']} | Go-live: {row['Go-Live Date (Actual / Planned)']} | FTE saved: {row['FTE Saved']} | "
            f"Apps: {row['Applications Used']} | Tech: {row[TECH]} | Desc: {str(row[DESC])[:desc_chars]}{more}")
