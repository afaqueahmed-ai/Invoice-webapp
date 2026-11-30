"""
InvoiceAI - AI Invoice / Receipt / Expense Extractor
For shops and freelancers. Built with Streamlit + Claude (vision) + SQLite.
"""
import base64
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime

import anthropic
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(page_title="InvoiceAI", page_icon="🧾", layout="wide")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
DB_PATH = os.environ.get("DB_PATH", "invoiceai.db")
DEFAULT_MODEL = "claude-sonnet-4-6"
MAX_FILE_MB = 15

CATEGORIES = {
    "Shop": [
        "Stock / Inventory", "Rent", "Electricity / Gas / Utilities",
        "Salaries / Wages", "Transport / Delivery", "Packaging",
        "Marketing / Ads", "Repairs / Maintenance", "Taxes / Fees",
        "Food / Misc", "Other",
    ],
    "Freelancer": [
        "Software / Subscriptions", "Internet / Phone",
        "Hardware / Equipment", "Marketing / Ads", "Travel / Transport",
        "Office / Coworking", "Contractors / Outsourcing",
        "Courses / Learning", "Bank / Platform Fees", "Taxes",
        "Food / Misc", "Other",
    ],
}
INCOME_CAT = "Income / Sales"
DIRECTIONS = ["expense", "income"]


def get_secret(name, default=None):
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return os.environ.get(name, default)


FREE_SCANS = int(get_secret("FREE_SCANS", 15))


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                salt BLOB NOT NULL,
                pw_hash TEXT NOT NULL,
                profile TEXT NOT NULL DEFAULT 'Shop',
                scans_used INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_file TEXT,
                file_hash TEXT,
                doc_type TEXT,
                direction TEXT NOT NULL DEFAULT 'expense',
                party TEXT,
                invoice_number TEXT,
                date TEXT,
                currency TEXT,
                subtotal REAL,
                tax REAL,
                discount REAL,
                total REAL,
                payment_method TEXT,
                category TEXT,
                notes TEXT,
                items_json TEXT,
                confidence REAL
            )"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_rec_user ON records(username)")


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------
def hash_pw(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def create_user(username, password, profile):
    username = username.strip().lower()
    if not re.fullmatch(r"[a-z0-9_.-]{3,30}", username):
        return "Username 3-30 characters ka ho (a-z, 0-9, _ . -)."
    if len(password) < 6:
        return "Password kam az kam 6 characters ka ho."
    salt = secrets.token_bytes(16)
    try:
        with db() as c:
            c.execute(
                "INSERT INTO users (username, salt, pw_hash, profile, created_at) VALUES (?,?,?,?,?)",
                (username, salt, hash_pw(password, salt), profile, datetime.utcnow().isoformat()),
            )
    except sqlite3.IntegrityError:
        return "Yeh username pehle se mojood hai."
    return None


def verify_user(username, password):
    username = username.strip().lower()
    with db() as c:
        row = c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
    if not row:
        return False
    return hmac.compare_digest(row["pw_hash"], hash_pw(password, row["salt"]))


def get_user(username):
    with db() as c:
        return c.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()


def set_profile(username, profile):
    with db() as c:
        c.execute("UPDATE users SET profile=? WHERE username=?", (profile, username))


def add_scan(username, n=1):
    with db() as c:
        c.execute("UPDATE users SET scans_used = scans_used + ? WHERE username=?", (n, username))


def auth_page():
    st.title("🧾 InvoiceAI")
    st.caption("Invoice, receipt aur kharcha — photo ya PDF se seconds mein data. Shops aur freelancers ke liye.")
    t_login, t_signup = st.tabs(["Login", "Sign up"])
    with t_login:
        with st.form("login_form"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Login", type="primary"):
                if verify_user(u, p):
                    st.session_state.user = u.strip().lower()
                    st.rerun()
                else:
                    st.error("Username ya password ghalat hai.")
    with t_signup:
        with st.form("signup_form"):
            u = st.text_input("Naya username")
            p = st.text_input("Password (min 6)", type="password")
            prof = st.radio("Aap kaun hain?", ["Shop", "Freelancer"], horizontal=True)
            if st.form_submit_button("Account banayein", type="primary"):
                err = create_user(u, p, prof)
                if err:
                    st.error(err)
                else:
                    st.session_state.user = u.strip().lower()
                    st.rerun()
    st.info("🔒 Aap ka data sirf aap ke account mein save hota hai. Aap kisi bhi waqt export ya delete kar sakte hain.")


# --------------------------------------------------------------------------
# Extraction (Claude vision + forced tool call => always structured JSON)
# --------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a meticulous bookkeeping data-extraction engine. Read the attached "
    "invoice, receipt, bill or expense voucher (image or PDF). It may be in English, "
    "Urdu, Arabic or mixed, printed or handwritten. Extract ONLY what is actually "
    "visible; never invent values. If a value is not visible use null or an empty string. "
    "Dates must be YYYY-MM-DD; if day/month is ambiguous assume DD/MM/YYYY (South Asian "
    "convention). Numbers must be plain numerics with no thousands separators or currency "
    "symbols. Currency must be an ISO code (Rs, Rs., ₨ => PKR; $ => USD only if clearly USD). "
    "'total' is the final amount payable. If the file is not a financial document or is "
    "unreadable, set readable=false."
)


def build_tool(categories):
    num = {"type": ["number", "null"]}
    return {
        "name": "save_extracted_document",
        "description": "Save the structured data extracted from the document.",
        "input_schema": {
            "type": "object",
            "properties": {
                "readable": {"type": "boolean"},
                "document_type": {
                    "type": "string",
                    "enum": ["invoice", "receipt", "bill", "expense_voucher", "other"],
                },
                "party_name": {
                    "type": "string",
                    "description": "The other party: supplier/shop for expenses, customer/client for income invoices.",
                },
                "invoice_number": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD or empty"},
                "currency": {"type": "string"},
                "line_items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "quantity": num,
                            "unit_price": num,
                            "amount": num,
                        },
                        "required": ["description"],
                    },
                },
                "subtotal": num,
                "tax_amount": num,
                "discount": num,
                "total": num,
                "payment_method": {"type": "string"},
                "category": {"type": "string", "enum": categories},
                "notes": {"type": "string"},
                "confidence": {"type": "number", "description": "0 to 1"},
            },
            "required": [
                "readable", "document_type", "party_name", "date", "currency",
                "line_items", "total", "category", "confidence",
            ],
        },
    }


def to_num(x):
    try:
        if x is None or x == "":
            return 0.0
        if isinstance(x, str):
            x = x.replace(",", "").strip()
        return float(x)
    except (ValueError, TypeError):
        return 0.0


def parse_date(s):
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def prepare_file(uploaded):
    """Return (content_block, sha256) for Claude."""
    raw = uploaded.getvalue()
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"File {MAX_FILE_MB}MB se barhi hai.")
    file_hash = hashlib.sha256(raw).hexdigest()
    if uploaded.name.lower().endswith(".pdf"):
        block = {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.standard_b64encode(raw).decode(),
            },
        }
        return block, file_hash
    img = Image.open(io.BytesIO(raw))
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.thumbnail((1800, 1800))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.standard_b64encode(buf.getvalue()).decode(),
        },
    }
    return block, file_hash


def get_client():
    key = st.session_state.get("own_key") or get_secret("ANTHROPIC_API_KEY")
    if not key:
        return None
    return anthropic.Anthropic(api_key=key, max_retries=3, timeout=90.0)


def extract_one(client, model, block, categories, direction):
    hint = (
        "This is an EXPENSE document (money the user paid to a supplier)."
        if direction == "expense"
        else "This is an INCOME document (an invoice the user issued to a customer)."
    )
    tool = build_tool(categories)
    resp = client.messages.create(
        model=model,
        max_tokens=2500,
        system=SYSTEM_PROMPT,
        tools=[tool],
        tool_choice={"type": "tool", "name": tool["name"]},
        messages=[
            {
                "role": "user",
                "content": [
                    block,
                    {"type": "text", "text": f"{hint} Extract all fields and call the tool."},
                ],
            }
        ],
    )
    for b in resp.content:
        if b.type == "tool_use":
            return b.input
    raise RuntimeError("Model ne structured jawab nahi diya.")


def normalize(raw, categories, direction):
    warnings = []
    items = []
    for it in raw.get("line_items") or []:
        desc = str(it.get("description") or "").strip()
        qty = to_num(it.get("quantity")) or 1.0
        unit = to_num(it.get("unit_price"))
        amt = to_num(it.get("amount"))
        if not amt and unit:
            amt = round(qty * unit, 2)
        if desc or amt:
            items.append({"description": desc, "quantity": qty, "unit_price": unit, "amount": amt})

    subtotal = to_num(raw.get("subtotal"))
    tax = to_num(raw.get("tax_amount"))
    discount = to_num(raw.get("discount"))
    total = to_num(raw.get("total"))
    items_sum = round(sum(i["amount"] for i in items), 2)
    if not subtotal and items_sum:
        subtotal = items_sum
    if not total and subtotal:
        total = round(subtotal + tax - discount, 2)

    if items and subtotal and abs(items_sum - subtotal) > max(1.0, 0.01 * subtotal):
        warnings.append("Items ka jama subtotal se match nahi karta — check karein.")
    if subtotal and total and abs((subtotal + tax - discount) - total) > max(1.0, 0.01 * total):
        warnings.append("Subtotal + tax - discount total ke barabar nahi — check karein.")

    d = parse_date(raw.get("date"))
    if not d:
        warnings.append("Date saaf nahi parhi gayi — aaj ki date lagayi hai, theek kar lein.")
        d = date.today()
    conf = to_num(raw.get("confidence"))
    if conf and conf < 0.7:
        warnings.append("AI ko is document par kam yaqeen hai — sab values dobara check karein.")

    category = raw.get("category") if raw.get("category") in categories else "Other"
    if direction == "income":
        category = INCOME_CAT

    return {
        "doc_type": raw.get("document_type") or "other",
        "party": str(raw.get("party_name") or "").strip(),
        "invoice_number": str(raw.get("invoice_number") or "").strip(),
        "date": d.isoformat(),
        "currency": (str(raw.get("currency") or "PKR").strip().upper() or "PKR")[:5],
        "direction": direction,
        "category": category,
        "subtotal": subtotal,
        "tax": tax,
        "discount": discount,
        "total": total,
        "payment_method": str(raw.get("payment_method") or "").strip(),
        "notes": str(raw.get("notes") or "").strip(),
        "items": items,
        "confidence": conf,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# Records helpers
# --------------------------------------------------------------------------
def is_duplicate(user, file_hash, party, inv_no, total):
    with db() as c:
        r = c.execute(
            """SELECT 1 FROM records WHERE username=? AND (
                 file_hash=? OR (party=? AND invoice_number!='' AND invoice_number=? AND total=?)
               ) LIMIT 1""",
            (user, file_hash, party, inv_no, total),
        ).fetchone()
    return r is not None


def insert_record(user, e):
    with db() as c:
        c.execute(
            """INSERT INTO records (username, created_at, source_file, file_hash, doc_type,
                 direction, party, invoice_number, date, currency, subtotal, tax, discount,
                 total, payment_method, category, notes, items_json, confidence)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                user, datetime.utcnow().isoformat(), e["name"], e["hash"], e["doc_type"],
                e["direction"], e["party"], e["invoice_number"], e["date"], e["currency"],
                e["subtotal"], e["tax"], e["discount"], e["total"], e["payment_method"],
                e["category"], e["notes"], json.dumps(e["items"], ensure_ascii=False),
                e["confidence"],
            ),
        )


def load_records(user):
    with db() as c:
        return pd.read_sql_query(
            "SELECT * FROM records WHERE username=? ORDER BY date DESC, id DESC",
            c, params=(user,),
        )


def all_categories():
    cats = []
    for v in CATEGORIES.values():
        for x in v:
            if x not in cats:
                cats.append(x)
    cats.append(INCOME_CAT)
    return cats


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def pending_editor(i, p, cats):
    d = p["data"]
    h = p["hash"]
    icon = "⚠️" if (p["dup"] or d["warnings"]) else "✅"
    title = f"{icon} {p['name']} — {d['party'] or 'unknown'} — {d['total']:,.2f} {d['currency']}"
    with st.expander(title, expanded=(i == 0)):
        if p["dup"]:
            st.warning("Yeh document pehle save ho chuka lagta hai (duplicate).")
        for w in d["warnings"]:
            st.warning(w)
        c1, c2, c3 = st.columns(3)
        party = c1.text_input("Party (supplier / customer)", d["party"], key=f"party_{h}")
        inv = c2.text_input("Invoice / Bill #", d["invoice_number"], key=f"inv_{h}")
        dt = c3.date_input("Date", parse_date(d["date"]) or date.today(), key=f"date_{h}")

        c1, c2, c3 = st.columns(3)
        direction = c1.selectbox(
            "Type", DIRECTIONS, index=DIRECTIONS.index(d["direction"]),
            format_func=lambda x: "Kharcha (expense)" if x == "expense" else "Aamdani (income)",
            key=f"dir_{h}",
        )
        cat_opts = cats + [INCOME_CAT]
        cat_idx = cat_opts.index(d["category"]) if d["category"] in cat_opts else cat_opts.index("Other")
        category = c2.selectbox("Category", cat_opts, index=cat_idx, key=f"cat_{h}")
        currency = c3.text_input("Currency", d["currency"], key=f"cur_{h}")

        c1, c2, c3, c4 = st.columns(4)
        subtotal = c1.number_input("Subtotal", value=float(d["subtotal"]), step=1.0, format="%.2f", key=f"sub_{h}")
        tax = c2.number_input("Tax", value=float(d["tax"]), step=1.0, format="%.2f", key=f"tax_{h}")
        discount = c3.number_input("Discount", value=float(d["discount"]), step=1.0, format="%.2f", key=f"disc_{h}")
        total = c4.number_input("Total", value=float(d["total"]), step=1.0, format="%.2f", key=f"tot_{h}")

        c1, c2 = st.columns(2)
        pay = c1.text_input("Payment method", d["payment_method"], key=f"pay_{h}")
        notes = c2.text_input("Notes", d["notes"], key=f"notes_{h}")

        st.caption("Line items (edit / add / delete kar sakte hain)")
        base = pd.DataFrame(d["items"], columns=["description", "quantity", "unit_price", "amount"])
        edited = st.data_editor(base, num_rows="dynamic", key=f"items_{h}", hide_index=True)
        items = []
        for _, r in edited.iterrows():
            desc = str(r["description"]) if pd.notna(r["description"]) else ""
            if desc.strip() or to_num(r["amount"]):
                items.append({
                    "description": desc.strip(),
                    "quantity": to_num(r["quantity"]),
                    "unit_price": to_num(r["unit_price"]),
                    "amount": to_num(r["amount"]),
                })
        skip = st.checkbox("Isay save na karein", value=False, key=f"skip_{h}")

    return {
        "skip": skip, "hash": h, "name": p["name"], "dup": p["dup"],
        "doc_type": d["doc_type"], "party": party.strip(), "invoice_number": inv.strip(),
        "date": dt.isoformat(), "currency": currency.strip().upper() or "PKR",
        "direction": direction,
        "category": INCOME_CAT if direction == "income" else (category if category != INCOME_CAT else "Other"),
        "subtotal": subtotal, "tax": tax, "discount": discount, "total": total,
        "payment_method": pay.strip(), "notes": notes.strip(), "items": items,
        "confidence": d["confidence"],
    }


def page_scan(user, profile):
    st.header("📷 Scan karein")
    cats = CATEGORIES[profile]
    client = get_client()
    row = get_user(user)
    using_own_key = bool(st.session_state.get("own_key"))
    remaining = max(FREE_SCANS - row["scans_used"], 0)

    if not client:
        st.error("API key set nahi hai. Settings mein apni Anthropic API key dalein, ya app owner secrets mein ANTHROPIC_API_KEY set kare.")
        return
    if using_own_key:
        st.caption("Aap apni API key use kar rahe hain — koi limit nahi.")
    else:
        st.caption(f"Free scans baqi: **{remaining}** / {FREE_SCANS}")

    direction = st.radio(
        "Yeh documents kis type ke hain?",
        DIRECTIONS, horizontal=True,
        format_func=lambda x: "Kharcha (supplier ki bill/receipt)" if x == "expense" else "Aamdani (mera banaya invoice)",
    )
    files = st.file_uploader(
        "Invoice / receipt upload karein (JPG, PNG, WEBP, PDF) — ek se zyada bhi chalenge",
        type=["jpg", "jpeg", "png", "webp", "pdf"], accept_multiple_files=True,
    )
    cam_files = []
    if st.toggle("Camera se photo lein"):
        shot = st.camera_input("Receipt ki photo")
        if shot is not None:
            cam_files = [shot]

    all_files = list(files) + cam_files
    if st.button("Extract karein", type="primary", disabled=not all_files):
        model = st.session_state.get("model", DEFAULT_MODEL)
        pending, errors, seen = [], [], set()
        bar = st.progress(0.0, text="Shuru...")
        for i, f in enumerate(all_files):
            bar.progress(i / len(all_files), text=f"{f.name} parh raha hoon...")
            if not using_own_key and get_user(user)["scans_used"] >= FREE_SCANS:
                errors.append(f"{f.name}: Free scans khatam. Settings mein apni API key dalein.")
                continue
            try:
                block, fh = prepare_file(f)
                if fh in seen:
                    continue
                seen.add(fh)
                raw = extract_one(client, model, block, cats + ["Other"] if "Other" not in cats else cats, direction)
                if not using_own_key:
                    add_scan(user)
                if not raw.get("readable", True):
                    errors.append(f"{f.name}: Document parha nahi ja saka (dhundla ya financial document nahi).")
                    continue
                data = normalize(raw, cats, direction)
                dup = is_duplicate(user, fh, data["party"], data["invoice_number"], data["total"])
                pending.append({"name": f.name, "hash": fh, "data": data, "dup": dup})
            except anthropic.AuthenticationError:
                errors.append("API key ghalat hai ya expire ho gayi.")
                break
            except anthropic.RateLimitError:
                errors.append(f"{f.name}: Rate limit lag gayi — thori der baad dobara try karein.")
            except anthropic.APIConnectionError:
                errors.append(f"{f.name}: Internet / API connection ka masla.")
            except anthropic.APIStatusError as e:
                errors.append(f"{f.name}: API error ({e.status_code}).")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{f.name}: {type(e).__name__}: {e}")
        bar.progress(1.0, text="Mukammal")
        st.session_state.pending = pending
        st.session_state.scan_errors = errors

    for err in st.session_state.get("scan_errors", []):
        st.error(err)

    pending = st.session_state.get("pending", [])
    if pending:
        st.subheader("Review karein, phir save karein")
        st.caption("AI ghalti kar sakta hai — save se pehle amounts zaroor dekh lein.")
        edited_list = [pending_editor(i, p, cats) for i, p in enumerate(pending)]
        allow_dups = st.checkbox("Duplicates bhi save karne dein", value=False)
        if st.button("✅ Sab save karein", type="primary"):
            saved = skipped = 0
            for e in edited_list:
                if e["skip"] or (e["dup"] and not allow_dups):
                    skipped += 1
                    continue
                insert_record(user, e)
                saved += 1
            st.session_state.pending = []
            st.session_state.scan_errors = []
            st.success(f"{saved} record save hue, {skipped} skip hue.")
            st.rerun()


def page_records(user, profile):
    st.header("📒 Records")
    df = load_records(user)
    if df.empty:
        st.info("Abhi koi record nahi. Pehle 'Scan' page se document extract karein.")
        return
    cats = all_categories()
    c1, c2, c3 = st.columns([2, 2, 2])
    q = c1.text_input("Search (party / invoice # / notes)")
    f_dir = c2.multiselect("Type", DIRECTIONS, default=DIRECTIONS)
    f_cat = c3.multiselect("Category", sorted(df["category"].dropna().unique()))
    f = df[df["direction"].isin(f_dir)]
    if f_cat:
        f = f[f["category"].isin(f_cat)]
    if q:
        mask = (
            f["party"].fillna("").str.contains(q, case=False)
            | f["invoice_number"].fillna("").str.contains(q, case=False)
            | f["notes"].fillna("").str.contains(q, case=False)
        )
        f = f[mask]

    view = f[[
        "id", "date", "party", "invoice_number", "direction", "category", "currency",
        "subtotal", "tax", "total", "payment_method", "notes",
    ]].copy()
    view["delete"] = False
    edited = st.data_editor(
        view, key="rec_editor", hide_index=True, disabled=["id"],
        column_config={
            "category": st.column_config.SelectboxColumn("category", options=cats),
            "direction": st.column_config.SelectboxColumn("direction", options=DIRECTIONS),
            "delete": st.column_config.CheckboxColumn("Delete?"),
        },
    )
    if st.button("Changes save karein", type="primary"):
        n_upd = n_del = 0
        with db() as c:
            for _, r in edited.iterrows():
                if bool(r["delete"]):
                    c.execute("DELETE FROM records WHERE id=? AND username=?", (int(r["id"]), user))
                    n_del += 1
                    continue
                d = parse_date(r["date"])
                c.execute(
                    """UPDATE records SET date=?, party=?, invoice_number=?, direction=?, category=?,
                       currency=?, subtotal=?, tax=?, total=?, payment_method=?, notes=?
                       WHERE id=? AND username=?""",
                    (
                        (d or date.today()).isoformat(),
                        str(r["party"] or ""), str(r["invoice_number"] or ""),
                        r["direction"] if r["direction"] in DIRECTIONS else "expense",
                        str(r["category"] or "Other"), str(r["currency"] or "PKR").upper(),
                        to_num(r["subtotal"]), to_num(r["tax"]), to_num(r["total"]),
                        str(r["payment_method"] or ""), str(r["notes"] or ""),
                        int(r["id"]), user,
                    ),
                )
                n_upd += 1
        st.success(f"{n_upd} update, {n_del} delete.")
        st.rerun()

    with st.expander("Kisi record ke line items dekhein"):
        rid = st.selectbox("Record ID", f["id"].tolist())
        raw_items = f.loc[f["id"] == rid, "items_json"].iloc[0]
        items = json.loads(raw_items or "[]")
        if items:
            st.dataframe(pd.DataFrame(items), hide_index=True)
        else:
            st.caption("Is record mein line items nahi.")


def page_dashboard(user, profile):
    st.header("📊 Dashboard")
    df = load_records(user)
    if df.empty:
        st.info("Dashboard ke liye pehle kuch records save karein.")
        return
    cur = st.selectbox("Currency", sorted(df["currency"].dropna().unique()))
    d = df[df["currency"] == cur].copy()
    d["month"] = pd.to_datetime(d["date"], errors="coerce").dt.strftime("%Y-%m")
    exp = d[d["direction"] == "expense"]
    inc = d[d["direction"] == "income"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total kharcha", f"{exp['total'].sum():,.0f} {cur}")
    m2.metric("Total aamdani", f"{inc['total'].sum():,.0f} {cur}")
    m3.metric("Net", f"{inc['total'].sum() - exp['total'].sum():,.0f} {cur}")
    m4.metric("Tax (kharche par)", f"{exp['tax'].sum():,.0f} {cur}")

    if not exp.empty:
        st.subheader("Category ke hisaab se kharcha")
        st.bar_chart(exp.groupby("category")["total"].sum().sort_values(ascending=False))
    st.subheader("Mahine ke hisaab se")
    monthly = d.pivot_table(index="month", columns="direction", values="total", aggfunc="sum").fillna(0)
    st.bar_chart(monthly)
    if not exp.empty:
        st.subheader("Top suppliers")
        top = (
            exp.groupby("party")["total"].agg(["sum", "count"])
            .sort_values("sum", ascending=False).head(10)
            .rename(columns={"sum": "total_spent", "count": "bills"})
        )
        st.dataframe(top)


def build_excel(df):
    rows = []
    for _, r in df.iterrows():
        for it in json.loads(r["items_json"] or "[]"):
            rows.append({
                "record_id": r["id"], "date": r["date"], "party": r["party"],
                "description": it.get("description"), "quantity": it.get("quantity"),
                "unit_price": it.get("unit_price"), "amount": it.get("amount"),
            })
    items_df = pd.DataFrame(rows, columns=[
        "record_id", "date", "party", "description", "quantity", "unit_price", "amount"])
    records = df.drop(columns=["username", "items_json", "file_hash"], errors="ignore")
    tmp = df.copy()
    tmp["month"] = pd.to_datetime(tmp["date"], errors="coerce").dt.strftime("%Y-%m")
    summary = (
        tmp.groupby(["currency", "direction", "category", "month"])[["subtotal", "tax", "total"]]
        .sum().reset_index()
    )
    out = io.BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        records.to_excel(w, sheet_name="Records", index=False)
        items_df.to_excel(w, sheet_name="Line Items", index=False)
        summary.to_excel(w, sheet_name="Summary", index=False)
    return out.getvalue()


def page_export(user, profile):
    st.header("⬇️ Export")
    df = load_records(user)
    if df.empty:
        st.info("Export ke liye koi record nahi.")
        return
    d1, d2 = st.columns(2)
    dates = pd.to_datetime(df["date"], errors="coerce")
    start = d1.date_input("Se", dates.min().date())
    end = d2.date_input("Tak", dates.max().date())
    mask = (dates.dt.date >= start) & (dates.dt.date <= end)
    sel = df[mask]
    st.caption(f"{len(sel)} records select hue.")
    st.download_button(
        "Excel (.xlsx) download", build_excel(sel),
        file_name=f"invoiceai_{date.today().isoformat()}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    csv = sel.drop(columns=["username", "items_json", "file_hash"], errors="ignore").to_csv(index=False)
    st.download_button(
        "CSV download", csv.encode("utf-8-sig"),
        file_name=f"invoiceai_{date.today().isoformat()}.csv", mime="text/csv",
    )


def page_settings(user, profile):
    st.header("⚙️ Settings")
    row = get_user(user)
    new_prof = st.radio("Profile", ["Shop", "Freelancer"], index=["Shop", "Freelancer"].index(profile), horizontal=True)
    if new_prof != profile:
        set_profile(user, new_prof)
        st.rerun()

    st.subheader("Apni API key (optional)")
    st.caption("Apni Anthropic API key dalenge to free-scan limit nahi lagegi. Key sirf is session mein rehti hai, database mein save nahi hoti.")
    key = st.text_input("Anthropic API key", type="password", value=st.session_state.get("own_key", ""))
    st.session_state.own_key = key.strip()
    st.session_state.model = st.text_input("Model", value=st.session_state.get("model", DEFAULT_MODEL))

    st.subheader("Usage")
    st.write(f"Free scans istemal: **{row['scans_used']} / {FREE_SCANS}**")

    st.subheader("Danger zone")
    ok = st.checkbox("Main apna saara data delete karna chahta hoon")
    if st.button("Saara data delete karein", disabled=not ok):
        with db() as c:
            c.execute("DELETE FROM records WHERE username=?", (user,))
        st.success("Saara data delete ho gaya.")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    init_db()
    if "user" not in st.session_state:
        auth_page()
        return
    user = st.session_state.user
    row = get_user(user)
    if row is None:
        del st.session_state["user"]
        st.rerun()
    profile = row["profile"]

    with st.sidebar:
        st.title("🧾 InvoiceAI")
        st.caption(f"👤 {user} · {profile}")
        page = st.radio("Menu", ["Scan", "Records", "Dashboard", "Export", "Settings"])
        if st.button("Logout"):
            for k in ("user", "pending", "scan_errors", "own_key"):
                st.session_state.pop(k, None)
            st.rerun()

    {
        "Scan": page_scan,
        "Records": page_records,
        "Dashboard": page_dashboard,
        "Export": page_export,
        "Settings": page_settings,
    }[page](user, profile)


main()
