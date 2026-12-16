"""Deterministic query engine: exact filters, counts, group-bys, rankings, ID lookup and semantic ranking.
The LLM is only used (optionally) to summarise semantic results, so numbers and lists are always correct."""
import re
import datetime as dt
from dataclasses import dataclass
import pandas as pd
from sklearn.metrics.pairwise import linear_kernel
from data import SHOW_COLS, DESC, TECH

NONE_MSG = "**No result found in the use case tracker details.**"


@dataclass
class Result:
    kind: str
    answer: str
    table: pd.DataFrame = None
    rows: pd.DataFrame = None      # full rows (for expanders / LLM context)
    note: str = ""
    approx: bool = False           # True when there is no exact match, so a meaning-based search should run
    pool: pd.DataFrame = None      # rows that pass the exact filters


GENERIC = set("""use case cases usecase usecases show list give find which what who whom tell about details detail me all any using uses used
that have has with from for and the are is of in on to by per a an do does can we our i my please there where when how many much
number count total sum average avg mean each every wise across breakdown split distribution grouped top highest lowest most least
largest biggest smallest best fewest maximum minimum max min bottom first than more less those these it its be been were was
get display need want like related regarding between under over into out up down as at or not no yes also only just should
would could will shall may might must know kindly let currently current present tracker portfolio data record records
see view check provide display their his her them he she own owns owning handle handles handled handling managed manages
bring got there's available exist exists different distinct unique name names overall along respective against
would could will shall may might must team teams business unit units save saves saved saving owned owner owners assigned responsible bot bots robot robots solution solutions""".split())
SYN = {"bill": "invoice", "bills": "invoice", "billing": "invoice", "supplier": "vendor", "suppliers": "vendor", "scan": "ocr",
       "scanning": "ocr", "scanned": "ocr", "extraction": "ocr", "extract": "ocr", "idp": "ocr", "agents": "agentic",
       "genai": "llm", "chatbot": "assistant", "hire": "onboarding", "joiner": "onboarding", "joiners": "onboarding",
       "leaver": "offboarding", "leavers": "offboarding", "reconcile": "reconciliation", "reconciling": "reconciliation",
       "customs": "export", "stock": "inventory", "staff": "employee", "staffing": "employee", "mail": "outlook", "emails": "email",
       "payments": "payment", "paying": "payment", "receipts": "cash", "collections": "dunning", "debt": "dunning"}

BU_RULES = [(r"customer service|customer support|service desk", ["Customer Service"]),
            (r"\bhr\b|human resources?", ["Human Resources"]), (r"\bfinance\b|\bfinancial\b|fp&a", ["Finance"]),
            (r"procurement|purchasing|sourcing", ["Procurement"]), (r"supply chain|logistics", ["Supply Chain"]),
            (r"manufacturing", ["Manufacturing"]), (r"\bsales\b|marketing", ["Sales & Marketing"]),
            (r"\blegal\b", ["Legal & Compliance"]), (r"quality|regulatory", ["Quality & Regulatory"]),
            (r"\btax\b|treasury", ["Tax & Treasury"]), (r"master data|\bmdm\b", ["Master Data"])]
TYPE_RULES = [(r"hybrid|rpa\s*\+\s*ai", ["Hybrid (RPA + AI)"]), (r"agentic", ["Agentic AI"]),
              (r"gen ?ai|copilots?|generative", ["GenAI Copilot"]), (r"idp / ocr|idp type", ["IDP / OCR"]), (r"\brpa\b", ["RPA"])]
PHASE_RULES = [(r"production support|\bbau\b", ["Production Support (BAU)"]), (r"hypercare", ["Hypercare"]),
               (r"on[- ]hold", ["On Hold"]), (r"retired|decommission\w*", ["Retired"]), (r"\buat\b|\btesting\b", ["UAT / Testing"]),
               (r"in development|under development|\bbuild\b|\bbuilding\b", ["Build"]), (r"\bdesign\b|\bdesigning\b", ["Design"]),
               (r"ideation|backlog", ["Ideation / Backlog"]),
               (r"\bpipeline\b", ["Ideation / Backlog", "Design", "Build", "UAT / Testing"]),
               (r"\blive\b|deployed|\bgone live\b", ["Hypercare", "Production", "Production Support (BAU)"]),
               (r"in production|\bproduction\b(?!\s+(order|planning))", ["Production"])]
COMP_RULES = [(r"non[- ]?sox", ["Non-SOX"]), (r"sox\s*(\+|and|&)\s*gxp", ["SOX + GxP"]), (r"\bsox\b", ["SOX", "SOX + GxP"]),
              (r"\bgxp\b", ["GxP", "SOX + GxP"]), (r"gdpr|privacy", ["GDPR / Privacy"]), (r"trade compliance|export control", ["Trade Compliance"])]
GEO_RULES = [(r"eastern europe", ["Eastern Europe"]), (r"\bemea\b|western europe", ["EMEA (Western Europe)"]),
             (r"\beurope\b", ["EMEA (Western Europe)", "Eastern Europe"]), (r"\bindia\b", ["India"]),
             (r"\bapac\b|\basia\b", ["APAC (Other)", "India"]), (r"latam|latin america", ["LATAM"]),
             (r"north america|\busa\b|\bus\b|america", ["North America"]), (r"\buk\b|ireland", ["UK & Ireland"]), (r"\bglobal\b", ["Global"])]
METRICS = [(r"\bfte\b|full[- ]time", "FTE Saved"), (r"net (annual )?benefit|savings|annual benefit", "Net Annual Benefit (USD)"),
           (r"development cost|dev cost|build cost|investment", "Development Cost (USD)"), (r"run cost", "Annual Run Cost (USD)"),
           (r"\broi\b", "3-Year ROI %"), (r"payback", "Payback (months)"), (r"hours saved|annual hours", "Annual Hours Saved"),
           (r"volume", "Monthly Volume (transactions)"), (r"priority", "Priority Score (1-3)"), (r"success rate", "Bot Success Rate %"),
           (r"exception rate", "Exception Rate %"), (r"accuracy", "Output Accuracy %")]
GROUPS = [(r"\b(?:bot\s*/?\s*)?(?:solution|bot) owners?\b|\bdevelopers?\b", "Bot / Solution Owner (Developer)"),
          (r"\b(?:process )?smes?\b|\bsubject matter experts?\b", "Process SMEs"),
          (r"\b(?:process[- ]?)?owners?\b|\bwho (?:owns|is owning)\b", "Process Owner"),
          (r"\bbusiness units?\b|\bbus?\b|\bdepartments?\b|\bdivisions?\b|\bfunctions?\b", "Business Unit"),
          (r"\bprocess areas?\b", "Process Area"), (r"\bphases?\b|\bstages?\b|\b(?<!rag )status\b", "Current Phase"),
          (r"\btypes?\b|\bcategor(?:y|ies)\b", "Use Case Type"), (r"\bcompliances?\b", "Compliance"),
          (r"\bgeograph(?:y|ies)\b|\bregions?\b|\bcountr(?:y|ies)\b|\blocations?\b", "Geography"),
          (r"\bcomplexity\b", "Complexity"), (r"\bimpact\b", "Business Impact"), (r"\bfeasibility\b", "Feasibility"),
          (r"\bplatforms?\b", "Automation Platform"), (r"\bprocess(?:es)?\b", "Process Area"), (r"\brag(?: status)?\b", "RAG Status"),
          (r"\btriggers?\b", "Trigger"), (r"\brun modes?\b", "Run Mode"), (r"\b(?:data )?sensitivity\b", "Data Sensitivity"),
          (r"\broi basis\b", "ROI Basis"),
          (r"\bapplications?\b|\bapps?\b", "__app"), (r"\bquarters?\b", "__quarter"), (r"\byears?\b", "__year")]
MULTI = {"__app": "Applications Used", "Process SMEs": "Process SMEs",
         "Bot / Solution Owner (Developer)": "Bot / Solution Owner (Developer)"}  # comma-separated cells
SUP = r"\b(top|highest|largest|biggest|most|best|maximum|max|lowest|smallest|least|fewest|minimum|min|bottom)\b"
ASC = r"lowest|smallest|least|fewest|minimum|\bmin\b|bottom"
TRIG = r"\b(per|by|each|every|wise|across|breakdown|split|distribution|grouped)\b"
PEOPLE = ["Process Owner", "Process SMEs", "Bot / Solution Owner (Developer)"]


def _whole(code):
    return rf"(?<![a-z0-9_]){re.escape(code)}(?![a-z0-9_])"


def _tcodes(column):
    """Every transaction code listed in the technical-components column, lower case."""
    codes = set()
    for v in column.astype(str):
        found = [t for t in re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", v) if re.search(r"\d", t)]
        for part in re.findall(r"SAP[^:;]*:\s*([^;]+)", v):
            found += re.findall(r"\b[A-Z][A-Z0-9_/\-]{2,}\b", part)
        for c in found:
            codes.add(c.lower())
            codes.update(x.lower() for x in c.split("/") if len(x) > 3)
    return codes


FIELDS = [(r"trigger", "Trigger"), (r"run mode", "Run Mode"), (r"sensitivity", "Data Sensitivity"),
          (r"human[- ]in|hitl", "Human-in-the-Loop"), (r"\bsmes?\b", "Process SMEs"), (r"developer|bot owner", "Bot / Solution Owner (Developer)"),
          (r"\bowner|who owns", "Process Owner"), (r"go[- ]?live", "Go-Live Date (Actual / Planned)"), (r"start date|started", "Start Date"),
          (r"\brag\b", "RAG Status"), (r"phase|\bstatus\b|stage", "Current Phase"), (r"platform", "Automation Platform"),
          (r"application|\bapps?\b|systems?\b", "Applications Used"), (r"t[- ]?codes?|technical|transaction", "Key Technical Components (T-codes / OCR / AI)"),
          (r"compliance", "Compliance"), (r"geograph|region|countr", "Geography"), (r"complexity", "Complexity"), (r"\bfte\b", "FTE Saved"),
          (r"development cost", "Development Cost (USD)"), (r"run cost", "Annual Run Cost (USD)"), (r"net (annual )?benefit", "Net Annual Benefit (USD)"),
          (r"payback", "Payback (months)"), (r"\broi\b", "3-Year ROI %"), (r"accuracy", "Output Accuracy %"), (r"success rate", "Bot Success Rate %"),
          (r"exception rate", "Exception Rate %"), (r"volume", "Monthly Volume (transactions)"), (r"remarks?|milestone", "Remarks / Next Milestone"),
          (r"business unit", "Business Unit"), (r"description|what does", "Description (As-Is Process & Automation Scope)")]


def _field_answer(df, ql):
    """'What is the trigger for GR/IR account clearing?' -> the value of that column for the named use case."""
    if re.search(r"use ?cases\b|usecases|how many|\bper\b|wise\b", ql) or not re.search(r"\b(what|who|when|which|tell|give|show)\b", ql):
        return None
    cols = [c for p, c in FIELDS if c in df.columns and re.search(p, ql)]
    if not cols:
        return None
    words = set(_tok(ql))
    scored = []
    for i, name in df["Use Case Name"].astype(str).items():
        n = [t for t in _tok(name) if len(t) > 1]
        hits = sum(t in words for t in n)
        if hits >= 2 and (hits >= 3 or hits / len(n) >= 0.6):
            scored.append((hits, hits / len(n), i))
    scored.sort(reverse=True)
    if not scored or (len(scored) > 1 and scored[0][:2] == scored[1][:2]):
        return None
    row = df.loc[scored[0][2]]
    lines = "\n".join(f"- **{c}:** {row[c] if str(row[c]) != '' else 'not recorded'}" for c in cols)
    return Result("detail", f"### {row['Use Case ID']}: {row['Use Case Name']}\n{lines}", rows=df.loc[[row.name]])


def _tok(s):
    return [t for t in re.findall(r"[a-z0-9][a-z0-9\-\./&]*", s.lower())]


def _label(filters):
    return "; ".join(f"{c} = {', '.join(v) if isinstance(v, list) else v}" for c, v in filters)


def _run(index, q: str, limit: int = 10) -> Result:
    df = index.df.copy()
    ql = q.lower().strip()
    ql = re.sub(r'["\u201c\u201d\u2018\u2019?!]', " ", ql)          # quotes around "Process Owner" etc.
    ql = re.sub(r"\bi\.\s?a\.?\s*(?=\d)|\bi a\s+(?=\d)", "ia ", ql)  # spoken IDs: "I.A. 14"
    ql = re.sub(r"-wise\b", " wise", ql).strip(" .")
    if not ql:
        return Result("none", "Please type a question.")
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    df["_gl"] = pd.to_datetime(df["Go-Live Date (Actual / Planned)"], format="%d-%b-%Y", errors="coerce")

    # ---- 1. ID lookup
    ids = [f"IA.{int(m):03d}" for m in re.findall(r"\bia[\s.\-]?(\d{1,3})\b", ql)]
    if ids:
        hit = df[df["Use Case ID"].isin(ids)]
        if hit.empty:
            return Result("none", f"{NONE_MSG} (ID {', '.join(ids)} is not in the tracker.)")
        cards = []
        for _, r in hit.head(5).iterrows():
            cards.append(
                f"### {r['Use Case ID']}: {r['Use Case Name']}\n"
                f"- **Business Unit:** {r['Business Unit']}  |  **Type:** {r['Use Case Type']}  |  **Platform:** {r['Automation Platform']}\n"
                f"- **Phase:** {r['Current Phase']}  |  **RAG:** {r['RAG Status']}  |  **Start:** {r['Start Date']}  |  **Go-live:** {r['Go-Live Date (Actual / Planned)']}\n"
                f"- **Process owner:** {r['Process Owner']}  |  **SMEs:** {r['Process SMEs']}  |  **Developer:** {r['Bot / Solution Owner (Developer)']}\n"
                f"- **Compliance:** {r['Compliance']}  |  **Geography:** {r['Geography']}  |  **Complexity:** {r['Complexity']}  |  **Impact:** {r['Business Impact']}  |  **Feasibility:** {r['Feasibility']}\n"
                f"- **Applications:** {r['Applications Used']}\n- **Technical components:** {r[TECH]}\n"
                f"- **FTE saved:** {r['FTE Saved']}  |  **Net annual benefit:** {r['Net Annual Benefit (USD)']}  |  **Payback (months):** {r['Payback (months)']}\n"
                f"- **Description:** {r[DESC]}")
        return Result("detail", "\n\n".join(cards), rows=hit)

    named = _field_answer(df, ql)
    if named:
        return named

    # ---- 2. entity extraction (each match is consumed so it is not reused as a keyword)
    w = ql
    filters, masks = [], []

    def take(pat):
        nonlocal w
        m = re.search(pat, w)
        if m:
            w = w[:m.start()] + " " + w[m.end():]
        return m

    def add(col, vals):
        valid = set(df[col].astype(str))
        vals = [v for v in vals if v in valid]
        for i, (c, v) in enumerate(filters):  # same column mentioned twice = OR
            if c == col and isinstance(v, list):
                v.extend(x for x in vals if x not in v); masks[i] = df[col].isin(v); return
        filters.append((col, vals or ["(none)"]))
        masks.append(df[col].isin(vals) if vals else pd.Series(False, index=df.index))

    # T-codes first, so no other rule can consume part of one
    codes = _tcodes(df[TECH])
    w = re.sub(r"\b([a-z_]{1,6}) (\d{1,3}[a-z]?)\b",                  # "MR 11" (typed or spoken) -> "mr11"
               lambda m: m[1] + m[2] if m[1] + m[2] in codes else m[0], w)
    found = [c for c in sorted(codes, key=len, reverse=True) if re.search(_whole(c), w)]
    if found:
        found.sort(key=w.find)
        hits = [df[TECH].astype(str).str.lower().str.contains(_whole(c), regex=True) for c in found]
        either = len(found) > 1 and re.search(r"\bor\b", w)
        for c in sorted(found, key=len, reverse=True):
            w = re.sub(_whole(c), " ", w)
        m = hits[0]
        for h in hits[1:]:
            m = (m | h) if either else (m & h)
        filters.append(("T-code", (" or " if either else " and ").join(c.upper() for c in found))); masks.append(m)
    w = re.sub(r"\bt[\s\-]?codes?\b|\btransaction codes?\b" + (r"|\btransactions?\b" if found else ""), " ", w)

    # go-live dates
    if re.search(r"go[- ]?lives?|going live|goes live|launch\w*|planned for", w):
        take(r"go[- ]?lives?|going live|goes live|launch\w*|planned for")
        today = dt.date.today()
        yr = re.search(r"\b(20\d\d)\b", w); qt = re.search(r"\bq([1-4])\b", w)
        cq = (today.month - 1) // 3 + 1
        if re.search(r"next quarter", w):
            qt_n, yr_n = (cq % 4) + 1, today.year + (1 if cq == 4 else 0)
        elif re.search(r"this quarter", w):
            qt_n, yr_n = cq, today.year
        else:
            qt_n = int(qt.group(1)) if qt else None
            yr_n = int(yr.group(1)) if yr else (today.year + 1 if re.search(r"next year", w) else today.year if re.search(r"this year", w) else None)
        for p in (r"next quarter|this quarter|next year|this year", r"\bq[1-4]\b", r"\b20\d\d\b"):
            take(p)
        if qt_n and yr_n is None and qt:
            yr_n = today.year
        if yr_n or qt_n:
            m = pd.Series(True, index=df.index)
            if yr_n: m &= df["_gl"].dt.year == yr_n
            if qt_n: m &= df["_gl"].dt.quarter == qt_n
            filters.append(("Go-Live", f"{'Q' + str(qt_n) + ' ' if qt_n else ''}{yr_n or ''}".strip())); masks.append(m)

    for rules, col in ((COMP_RULES, "Compliance"), (BU_RULES, "Business Unit")):
        for pat, vals in rules:
            if take(pat):
                add(col, vals)
    if re.search(r"\bIT\b", q):
        w = re.sub(r"\bit\b", " ", w, count=1); add("Business Unit", ["IT"])
    for rules, col in ((TYPE_RULES, "Use Case Type"), (PHASE_RULES, "Current Phase"), (GEO_RULES, "Geography")):
        for pat, vals in rules:
            if take(pat):
                add(col, vals)
    for col, key in (("Complexity", "complexity"), ("Business Impact", r"(?:business )?impact"), ("Feasibility", "feasibility")):
        m = take(rf"\b(high|medium|low)\s+{key}\b|\b{key}\s*(?:is|:|of)?\s*(high|medium|low)\b")
        if m: add(col, [(m.group(1) or m.group(2)).title()])
    m = take(r"\b(red|amber|green)\s+(?:rag\s+)?(?:status|rag)\b|\b(?:rag\s+)?(?:status|rag)\s*(?:is|:)?\s*(red|amber|green)\b")
    if m: add("RAG Status", [(m.group(1) or m.group(2)).title()])
    if take(r"human[- ]in[- ]the[- ]loop|\bhitl\b"): add("Human-in-the-Loop", ["Yes"])
    if take(r"\bunattended\b"): add("Run Mode", ["Unattended"])
    # people (full names)
    names = set()
    for c in PEOPLE:
        for v in df[c].astype(str):
            names.update(n.strip() for n in v.split(",") if n.strip())
    for n in sorted(names, key=len, reverse=True):
        if n.lower() in w:
            w = w.replace(n.lower(), " ")
            m = pd.Series(False, index=df.index)
            role = next((c for p, c in GROUPS[:3] if re.search(p, ql)), None)
            if role == "Process Owner" and not re.search(r"process[- ]?owner", ql):
                role = None  # plain "owner" stays broad: any role
            for c in ([role] if role else PEOPLE): m |= df[c].astype(str).str.contains(n, regex=False)
            if role:
                w = re.sub(next(p for p, c in GROUPS if c == role), " ", w)
            filters.append((role or "Person", n)); masks.append(m); break
    # applications and T-codes
    apps = set()
    for v in df["Applications Used"].astype(str):
        for a in v.split(","):
            a = a.strip()
            if a: apps.add(a.lower()); apps.add(a.split()[0].lower())
    apps = {a for a in apps if len(a) >= 3 and a not in {"web", "bank", "mes", "pdf", "d&b"}} | {"d&b"}
    for a in sorted(apps, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", w):
            w = re.sub(rf"(?<![a-z0-9]){re.escape(a)}(?![a-z0-9])", " ", w)
            filters.append(("Application", a)); masks.append(df["Applications Used"].astype(str).str.lower().str.contains(a, regex=False))
    sub_mask = pd.Series(True, index=df.index)
    for m in masks: sub_mask &= m
    sub = df[sub_mask]
    flabel = _label(filters)
    ftxt = f" (filters: {flabel})" if filters else ""

    # ---- 3. intents
    metric = None
    for p, c in METRICS:
        if re.search(p, ql):
            metric = c; w = re.sub(p, " ", w); break
    sup = re.search(SUP, ql)
    asc = bool(re.search(ASC, ql))
    gpat, gcol = next(((p, c) for p, c in GROUPS if re.search(p, ql)), (None, None))
    trig = bool(re.search(TRIG, ql))
    is_count = bool(re.search(r"how many|number of|\bcount\b|total number", ql))
    pinned = {c for c, _ in filters}
    if gcol and not trig and (gcol in pinned or (gcol in PEOPLE and pinned & set(PEOPLE + ["Person"]))):
        gcol = None  # the column is already a filter ("use cases owned by X"), so it is not a breakdown
    agg_fn = "mean" if re.search(r"average|avg|mean", ql) else "sum"
    agg_words = bool(re.search(r"total|sum|overall|how much|average|avg|mean|combined", ql))
    sub = sub.copy()

    def keywords(text):
        return [t.strip(".-/&") for t in _tok(text)
                if t.strip(".-/&") and t not in GENERIC and not re.fullmatch(r"\d+", t)]

    # group-by: "X wise / per X", "most X", or a question that is only about the column itself
    grouped = False
    if gcol:
        rest = keywords(re.sub(gpat, " ", w))
        asks = is_count or bool(re.search(r"\bwhich\b|\bwho\b|\blist\b|\bshow\b|\bwhat\b|\ball\b", ql))
        grouped = trig or bool(sup) or (asks and not rest)
    if grouped:
        s, used, ignored = sub.copy(), [], []
        for t in rest:  # other words in the question narrow the rows ("invoice use cases per owner")
            hit = _mentions(s, t)
            if hit.any(): s = s[hit]; used.append(t)
            else: ignored.append(t)
        if used: ftxt = f" (filters: {'; '.join(filter(None, [flabel, 'mentions ' + ' + '.join(used)]))})"
        if s.empty: return Result("none", f"{NONE_MSG}{ftxt}")
        total = len(s)
        if gcol in MULTI:
            s = s.assign(_g=s[MULTI[gcol]].astype(str).str.split(",")).explode("_g")
            s["_g"] = s["_g"].str.strip()
            s = s.drop_duplicates(["Use Case ID", "_g"])  # same name twice in one cell counts once
        elif gcol == "__year": s["_g"] = s["_gl"].dt.year.astype("Int64").astype(str)
        elif gcol == "__quarter": s["_g"] = s["_gl"].dt.year.astype("Int64").astype(str) + " Q" + s["_gl"].dt.quarter.astype("Int64").astype(str)
        else: s["_g"] = s[gcol].astype(str)
        s["_g"] = s["_g"].astype(str).str.strip().replace("", "(blank)")
        s["_fte"] = pd.to_numeric(s["FTE Saved"], errors="coerce"); s["_net"] = pd.to_numeric(s["Net Annual Benefit (USD)"], errors="coerce")
        s["_m"] = pd.to_numeric(s[metric], errors="coerce") if metric else 1
        gname = {"__app": "Application", "__year": "Year", "__quarter": "Quarter"}.get(gcol, gcol)
        g = s.groupby("_g").agg(**{"Use Cases": ("Use Case ID", "nunique"), "FTE Saved": ("_fte", "sum"),
                                   "Net Annual Benefit (USD)": ("_net", "sum"), "_m": ("_m", agg_fn),
                                   "Use Case IDs": ("Use Case ID", lambda x: ", ".join(sorted(set(x))))})
        g = g.round(2).reset_index().rename(columns={"_g": gname})
        key = "_m" if metric else "Use Cases"
        g = g.sort_values([key, gname], ascending=[asc if sup else False, True])
        if metric:
            mcol = f"{metric} ({agg_fn})"
            g = g.rename(columns={"_m": mcol})
            top = g.iloc[0]
            ans = (f"By **{gname}**{ftxt}: **{top[gname]}** has the {'lowest' if asc else 'highest'} {metric} ({agg_fn}) at {round(float(top[mcol]), 2)}."
                   if sup else f"{metric} ({agg_fn}) by **{gname}**{ftxt}.")
        else:
            g = g.drop(columns="_m")
            best = int(g["Use Cases"].iloc[0])
            names = ", ".join(f"**{n}**" for n in g[g["Use Cases"] == best][gname])
            if sup:
                ans = f"**{gname}** with the {'fewest' if asc else 'most'} use cases{ftxt}: {names} ({best})."
            else:
                ans = f"**{total} use cases** across **{len(g)}** values of **{gname}**{ftxt}. Highest: {names} ({best})."
        if gcol in MULTI: ans += f" (A use case can have several values of {gname}, so rows add up to more than the total.)"
        res = Result("group", ans, table=g.reset_index(drop=True))
        if ignored: res.note = f"Not found in the tracker, so not applied: {', '.join(ignored)}."
        return res

    # top-N rows by metric
    if sup and metric:
        n = re.search(r"\b(?:top|bottom|first|lowest|highest|largest|smallest|best|worst)\s*(\d+)", ql); n = int(n.group(1)) if n else 5
        s = sub.assign(_v=pd.to_numeric(sub[metric], errors="coerce")).dropna(subset=["_v"]).sort_values("_v", ascending=asc).head(n)
        if s.empty: return Result("none", NONE_MSG + ftxt)
        t = s[["Use Case ID", "Use Case Name", "Business Unit", "Current Phase", metric]]
        return Result("rank", f"{'Lowest' if asc else 'Highest'} {len(s)} use cases by **{metric}**{ftxt}.", table=t.reset_index(drop=True), rows=s)

    # scalar count / sum
    resid = keywords(w)
    if metric and agg_words and not resid:
        v = pd.to_numeric(sub[metric], errors="coerce")
        val = v.mean() if agg_fn == "mean" else v.sum()
        return Result("scalar", f"**{agg_fn.title() if agg_fn == 'mean' else 'Total'} {metric}: {round(float(val), 2) if pd.notna(val) else 0}** across {len(sub)} use cases{ftxt}.", table=_show(sub), rows=sub)
    if is_count and not resid:
        if sub.empty: return Result("none", f"{NONE_MSG} (0 use cases{ftxt}.)")
        return Result("count", f"**{len(sub)} use case{'' if len(sub) == 1 else 's'}**{ftxt}.", table=_show(sub), rows=sub)

    if is_count and resid and not (metric and agg_words):
        hit, label = sub, []
        for t in resid:
            hit = hit[_mentions(hit, t)]; label.append(t)
        text = "; ".join(filter(None, [flabel, "mentions " + " + ".join(label)]))
        if hit.empty:
            return Result("none", f"{NONE_MSG} (0 use cases; filters: {text}.)", approx=True, pool=sub)
        return Result("count", f"**{len(hit)} use case{'' if len(hit) == 1 else 's'}** (filters: {text}).", table=_show(hit), rows=hit)

    # ---- 4. list or semantic
    if not resid:
        if not filters and not re.search(r"\ball\b|every|list|show", ql):
            return Result("none", f"{NONE_MSG} Try naming an application, process, business unit, phase or T-code.", approx=True)
        if sub.empty: return Result("none", f"{NONE_MSG}{ftxt}")
        fte = round(float(pd.to_numeric(sub["FTE Saved"], errors="coerce").sum()), 1)
        return Result("list", f"**{len(sub)} use case{'' if len(sub) == 1 else 's'}**{ftxt}. Total FTE saved: {fte}.", table=_show(sub), rows=sub)
    qx = " ".join(resid + [SYN[t] for t in resid if t in SYN])
    scores = linear_kernel(index.vec.transform([qx]), index.matrix).ravel()
    scores = pd.Series(scores, index=index.df.index).reindex(df.index).where(sub_mask, 0)

    # exact: every remaining word of the question is found in the row (any column)
    hit = sub
    for t in resid:
        hit = hit[_mentions(hit, t)]
    if len(hit):
        order = scores.loc[hit.index].sort_values(ascending=False)
        total = len(order); order = order.head(limit)
        s = df.loc[order.index].copy(); s.insert(0, "Match Score", order.round(3).values)
        ans = f"**{total} use case{'' if total == 1 else 's'}** match “{q.strip()}”{ftxt}" + (f"; showing the best {len(s)}." if total > len(s) else ".")
        return Result("semantic", ans, table=_show(s, True), rows=s)

    if found and len(sub):  # an exact T-code match is never discarded because of other words
        return Result("list", f"**{len(sub)} use case{'' if len(sub) == 1 else 's'}**{ftxt}.", table=_show(sub), rows=sub,
                      note=f"Not found in the tracker, so not applied: {', '.join(resid)}.")
    best = scores.max()
    if best <= 0:
        return Result("none", f"{NONE_MSG}{ftxt}", approx=not sub.empty, pool=sub)
    keep = scores[scores >= max(0.35 * best, 0.02)].sort_values(ascending=False)
    total = len(keep); keep = keep.head(limit)
    s = df.loc[keep.index].copy(); s.insert(0, "Match Score", keep.round(3).values)
    ans = f"**{total} related use case{'' if total == 1 else 's'}** found for “{q.strip()}”{ftxt}" + (f"; showing the best {len(s)}." if total > len(s) else ".")
    return Result("semantic", ans, table=_show(s, True), rows=s, approx=True, pool=sub)


def _mentions(d, word):
    """Rows whose searchable text contains the word (or a synonym), matched from the start of a word."""
    if d.empty:
        return pd.Series(False, index=d.index)
    text = d.drop(columns=["_gl", "_g", "Match Score"], errors="ignore").astype(str).agg(" | ".join, axis=1).str.lower()
    forms = {word, SYN.get(word, word)}
    forms |= {f[:-1] for f in forms if len(f) > 3 and f.endswith("s")}
    return text.str.contains("|".join(rf"(?<![a-z0-9]){re.escape(f)}" for f in forms), regex=True)


def show_table(d):
    return _show(d)


def _show(d, score=False):
    cols = (["Match Score"] if score else []) + [c for c in SHOW_COLS if c in d.columns]
    return d[cols].reset_index(drop=True)


_WORDS = set("""finance human resources procurement supply chain manufacturing sales marketing customer service legal quality regulatory treasury
master data production hypercare agentic hybrid genai copilot compliance geography complexity feasibility business impact salesforce
sharepoint databricks workiva invoice vendor reconciliation onboarding inventory""".split())


def run_query(index, q: str, limit: int = 10) -> Result:
    """Run the query; if nothing is found, retry once after fixing likely typos (e.g. 'Finanace')."""
    res = _run(index, q, limit)
    if res.kind != "none" or res.table is not None:
        return res
    import difflib
    vocab = set(index.vec.vocabulary_) | _WORDS
    vocab = {v for v in vocab if " " not in v}
    fixed, changed = [], False
    for tok in re.findall(r"[A-Za-z0-9&\-\.]+|\W+", q):
        t = tok.lower()
        if tok.strip() and len(t) >= 5 and t.isalpha() and t not in vocab:
            m = difflib.get_close_matches(t, vocab, n=1, cutoff=0.82)
            if m: fixed.append(m[0]); changed = True; continue
        fixed.append(tok)
    if not changed:
        return res
    q2 = "".join(fixed)
    r2 = _run(index, q2, limit)
    if r2.kind != "none":
        r2.note = f"Showing results for “{q2.strip()}” (possible typo corrected)."
        return r2
    return res
