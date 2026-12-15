"""Read a SharePoint list straight into the tracker table using Microsoft Graph (read-only)."""
import time
import msal
import pandas as pd
import requests
from data import clean

GRAPH = "https://graph.microsoft.com/v1.0"
# If your list uses different column names, map them here: {"Your column": "Expected column"}
COLUMN_ALIASES = {"Title": "Use Case Name"}


def _token(tenant, client_id, secret):
    app = msal.ConfidentialClientApplication(
        client_id, authority=f"https://login.microsoftonline.com/{tenant}", client_credential=secret)
    r = app.acquire_token_for_client(scopes=["https://graph.microsoft.com/.default"])
    if "access_token" not in r:
        raise RuntimeError(f"Sign-in failed: {r.get('error_description', r)}")
    return r["access_token"]


def _get(url, headers, params=None):
    for _ in range(5):
        r = requests.get(url, headers=headers, params=params, timeout=60)
        if r.status_code == 429:  # throttled: wait and retry
            time.sleep(int(r.headers.get("Retry-After", 5)))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("Microsoft Graph kept throttling the request; try again later.")


def _pages(url, headers, params=None):
    while url:
        j = _get(url, headers, params)
        yield from j.get("value", [])
        url, params = j.get("@odata.nextLink"), None


def _flat(v):
    """Turn SharePoint field values (person, lookup, multi-choice) into plain text."""
    if isinstance(v, dict):
        return v.get("LookupValue") or v.get("Email") or v.get("Title") or v.get("Description") or str(v)
    if isinstance(v, list):
        return ", ".join(str(_flat(x)) for x in v)
    return v


def rows_to_df(items, col_names) -> pd.DataFrame:
    rows = []
    for it in items:
        f = it.get("fields", {})
        row = {col_names.get(k, k): _flat(v) for k, v in f.items() if not k.startswith("@odata")}
        rows.append(row)
    df = pd.DataFrame(rows)
    ren = {k: v for k, v in COLUMN_ALIASES.items() if k in df.columns and v not in df.columns}
    return clean(df.rename(columns=ren))


def load_sharepoint(tenant, client_id, secret, hostname, site_path, list_name) -> pd.DataFrame:
    """hostname e.g. contoso.sharepoint.com ; site_path e.g. /sites/AutomationCoE ; list_name = list display name."""
    h = {"Authorization": f"Bearer {_token(tenant, client_id, secret)}"}
    site = _get(f"{GRAPH}/sites/{hostname}:{site_path}", h)["id"]
    lists = list(_pages(f"{GRAPH}/sites/{site}/lists", h, {"$select": "id,displayName"}))
    match = [l["id"] for l in lists if l["displayName"].strip().lower() == list_name.strip().lower()]
    if not match:
        raise ValueError(f"List '{list_name}' not found. Available: {[l['displayName'] for l in lists]}")
    lid = match[0]
    col_names = {c["name"]: c["displayName"] for c in _pages(f"{GRAPH}/sites/{site}/lists/{lid}/columns", h)}
    items = _pages(f"{GRAPH}/sites/{site}/lists/{lid}/items", h, {"$expand": "fields", "$top": "500"})
    return rows_to_df(items, col_names)
