"""Builds anxiety_pipeline.ipynb from the cell list below.

The notebook contains the full analysis; this script keeps its source reviewable
in plain text. Interpretation cells are written after reading the executed
outputs and live in INTERPRETATIONS.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent
NOTEBOOK = HERE / "anxiety_pipeline.ipynb"

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.removeprefix("\n").removesuffix("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.removeprefix("\n").removesuffix("\n")))


def interp(key):
    text = INTERPRETATIONS.get(key, "*Interpretation pending: written after the cell above has run.*")
    md(text)


from interpretations import INTERPRETATIONS  # noqa: E402

def journal_photos():
    # Embed the original photographs so the saved notebook carries its own images.
    # Rotation is a display transform; the source JPEG bytes stay unchanged.
    from base64 import b64encode
    overview = b64encode((HERE / "images/arabic_journal_overview.jpg").read_bytes()).decode("ascii")
    detail = b64encode((HERE / "images/arabic_journal_monthly_detail.jpg").read_bytes()).decode("ascii")
    return f'''<div style="max-width:900px;margin:0 auto;">
<div style="position:relative;width:100%;padding-top:75%;overflow:hidden;">
<img src="data:image/jpeg;base64,{overview}" alt="Original Arabic journal page with handwritten monthly ratings" style="position:absolute;left:50%;top:50%;width:75%;max-width:none;height:auto;transform:translate(-50%,-50%) rotate(-90deg);" />
</div>
<p><em>Figure 3a. A page from my original Arabic journal.</em></p>
<div style="max-width:700px;margin:28px auto 0;">
<img src="data:image/jpeg;base64,{detail}" alt="Closer view of Arabic monthly tracking columns and handwritten entries" style="display:block;width:100%;height:auto;" />
</div>
<p><em>Figure 3b. A closer view of the daily ratings.</em></p>
</div>'''




# ---------------------------------------------------------------------------
# 0. Title
# ---------------------------------------------------------------------------
md(r"""
# Can My Habits Forecast Tomorrow's Anxiety?

**Mariam Soliman · Capstone project**

I use my daily journal to ask how well I can forecast tomorrow's anxiety, and whether sleep, exercise and socializing add anything beyond my recent anxiety. I compare ridge regression and random forests using forecasts made in calendar order.
""")

# ---------------------------------------------------------------------------
# 1. Motivation and question
# ---------------------------------------------------------------------------
md(r"""
## 1. Why I'm doing this

Since January 2023 I've written in a journal every day as part of therapy. I wrote it in Arabic, and every entry has the same five things: how much I slept, how well I slept, whether I exercised, whether I saw people in person, and how anxious I felt by the evening.

I started it because of something my therapist told me early on: once my lifestyle habits get better, my anxiety will be something I can control. I've held on to that idea for more than three years. Now I have 1,380 days of entries, and I want to see what my own data actually says about it.

### My question

> **Using only what I know by tonight, can I predict how anxious I'll feel tomorrow evening? And do my sleep, exercise and socializing tell me anything that my recent anxiety doesn't already tell me?**

The second part is the one I really care about. When I read back through the journal, my bad days usually come in groups, so just guessing tomorrow will be like today is probably already a decent forecast. If my habits matter for prediction, a model that knows about them should beat that guess. If it can't, that's still a real answer, and probably a useful one for me.

Along the way I also want to answer three smaller questions:

1. Which habit tells me the most: sleep, exercise or socializing?
2. Do bad nights add up? Are three bad nights in a row worse than each night on its own would suggest?
3. Could a model warn me the evening before a high-anxiety day (6/10 or more)?

The anxiety number is my own 0–10 rating at the end of the day. It isn't a clinical scale and nothing here is a diagnosis. Also, everything in this notebook is about prediction. If bad sleep predicts high anxiety, that doesn't prove bad sleep causes it. It could easily go the other way, because anxious days make it harder to sleep.

""")

# ---------------------------------------------------------------------------
# 2. Pipeline overview and setup
# ---------------------------------------------------------------------------
md(r"""
## 2. The pipeline

This is the path from my journal to a next-day forecast. The grey boxes show the translation and merging done before this analysis. The blue boxes show the steps developed in this notebook.
""")

code(r"""
import re
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore", category=FutureWarning)
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

DATA_RAW = Path("data/raw/mariams_anxiety_raw.csv")
DATA_PROCESSED = Path("data/processed")
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

# One small palette for every figure: dark ink for text, a light grid,
# blue for the main series and orange for the second one.
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
BLUE, BLUE_LIGHT, ORANGE = "#2a78d6", "#9ec5f4", "#eb6834"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#c9c8c3", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "font.size": 10, "lines.linewidth": 2,
    "legend.frameon": False, "axes.axisbelow": True,
})

print(f"pandas {pd.__version__} · numpy {np.__version__}")
""")

code(r"""
def draw_pipeline():
    upstream = ["Arabic journal\n(daily entries)", "LLM translation\nto English", "Merged CSV\n1,380 daily rows"]
    in_notebook = ["Parse & audit\nevery cell", "Clean\n(range rules)", "Explore\n(persistence, links)",
                   "Features through t\n1,365 forecasts · 17 inputs", "Split eligible forecasts\n899 / 184 / 282", "Baselines · ridge\n· random forest",
                   "Evaluate &\nquantify uncertainty"]
    stages = [(s, "#ecebe7") for s in upstream] + [(s, "#dbe8f9") for s in in_notebook]

    fig, ax = plt.subplots(figsize=(14, 3.3))
    ax.set_xlim(0, 5 * 2.8)
    ax.set_ylim(0.55, 4.0)
    ax.axis("off")
    w, h = 2.3, 1.15
    for i, (label, fill) in enumerate(stages):
        row, col = divmod(i, 5)
        x, y = col * 2.8 + 0.2, 2.75 - row * 1.55
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=fill, edgecolor="#9a9994", linewidth=1))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9, color=INK)
        if i < len(stages) - 1:
            if col < 4:
                ax.annotate("", xy=(x + 2.8, y + h / 2), xytext=(x + w, y + h / 2),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
            else:  # wrap to the start of the next row
                x_start, y_mid = 0.2 + w / 2, y - 0.2
                ax.plot([x + w / 2, x + w / 2, x_start], [y, y_mid, y_mid], color=MUTED, lw=1.2)
                ax.annotate("", xy=(x_start, y - 0.4), xytext=(x_start, y_mid),
                            arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2))
    ax.set_title("From journal entries to next-day forecasts", pad=6)
    ax.text(0.2, 0.75, "Grey: source preparation   ·   Blue: analysis performed in this notebook",
            fontsize=8.5, color=INK_2)
    plt.tight_layout()
    plt.show()


draw_pipeline()
""")

md(r"""
### Why I used classes

I use four small classes to load the journal, clean its entries and build the forecasting inputs.

| Class | What it does |
|---|---|
| `DailyLogParser` | Turns one raw text cell (`"two"`, `"4/5"`, `" 2 "`) into a number and remembers which rule it used |
| `DailyLogLoader` | Reads the CSV as text, runs every cell through the parser, and checks there's exactly one row per day |
| `DataCleaner` | Applies the valid ranges from my codebook and logs every value it rejects |
| `FeatureBuilder` | Builds inputs from information available by the issue evening; keeps targets and dates separate |

I had two reasons for this. First, the same rules have to behave the same way on all five columns. Second, I wanted every change to the data to be logged. That way every count I report later comes from the code itself, not from me counting rows by hand.
""")

# ---------------------------------------------------------------------------
# 3. The data
# ---------------------------------------------------------------------------
md(r"""
## 3. The data

### Where it came from

I wrote the journal in Arabic, spread across several spreadsheet sheets. To work with it, I used Claude to translate the entries into English and merged the sheets into one CSV with one row per day, from 1 January 2023 to 11 October 2026. I checked roughly 120 days against the Arabic originals and found the translated values consistent. 

Translating can create its own mistakes. For example, a number might come out as a word (`"seven"`) or as a label (`"Fair"`) instead of a digit. So in Section 4 I treat anything like that as a data problem to find and fix.

### Examples from my Arabic journal


""")

md(journal_photos())

md(r"""
### What each row means

Each row is one day, and every variable is something I rated myself on a fixed scale:

| Variable | Arabic | Scale | What the numbers mean |
|---|---|---|---|
| `sleep_adequacy` | كفاية النوم | 1–5 | 1 nowhere near enough · 2 insufficient · 3 somewhat enough · 4 mostly enough · 5 fully enough |
| `sleep_quality` | جودة النوم | 1–5 | 1 very poor · 2 poor · 3 fair · 4 good · 5 excellent |
| `exercise_frequency` | عدد مرات ممارسة الرياضة | 0–2 | Separate exercise sessions of at least 10 minutes |
| `socializing_frequency` | عدد مرات التواصل وجهًا لوجه | count ≥ 0 | Separate in-person encounters of at least 10 minutes (I count encounters, not people) |
| `anxiety_level` | مستوى القلق | 0–10 | My evening rating, from 0 (no anxiety) to 10 (extremely high) |

For example, the row `2, 4, 1, 3, 6` means: *I didn't get enough sleep, but the sleep itself was good. I exercised once, had three separate social encounters, and rated my evening anxiety 6/10.* Two rules from my codebook are so important for cleaning. **A blank or `N/A` means I didn't record it, not zero.** And **a number outside its scale is a recording mistake.**

### When each value was recorded

My journal doesn't have exact timestamps it's just the day, so I have to make assumptions about timing.
| Variable on date *t* | What I assume it describes |
|---|---|
| `sleep_adequacy`, `sleep_quality` | The night **before** day *t* |
| `exercise_frequency`, `socializing_frequency` | What I did **during** day *t* |
| `anxiety_level` | How I felt at the **end** of day *t* |

On the evening of day *t* I already know last night's sleep, today's exercise and socializing, and today's anxiety. What I don't know yet is how I'll sleep tonight, because that only appears in tomorrow's row. So a forecast of tomorrow's anxiety made tonight can only use today's row and the ones before it. Using tomorrow's sleep would be cheating, even though it's sitting right there in the dataset.
""")

# ---------------------------------------------------------------------------
# 4. Audit and cleaning
# ---------------------------------------------------------------------------
md(r"""
## 4. First: what goes wrong if I load the file the normal way?

Before writing any cleaning code, I wanted to see what the usual pandas approach does to my file. A straightforward first attempt is to let `pd.to_datetime` figure out the dates and let `pd.to_numeric(errors="coerce")` turn everything into numbers. The strict date conversion raises an error. Permissive mixed-format parsing and numeric coercion run, but quietly make mistakes.
""")

code(r"""
naive = pd.read_csv(DATA_RAW)
VALUE_COLUMNS = ["sleep_adequacy", "sleep_quality", "exercise_frequency",
                 "socializing_frequency", "anxiety_level"]

# 1) Dates: the strict default refuses the file ...
try:
    pd.to_datetime(naive["date"])
except ValueError as err:
    print("pd.to_datetime (default):", str(err).splitlines()[0])

# ... and the permissive "mixed" mode quietly guesses month-first.
naive_dates = pd.to_datetime(naive["date"], format="mixed")
steps = naive_dates.diff().dt.days
print("\npd.to_datetime(format='mixed'):")
print(f"  '12/11/2023' was read as {naive_dates[naive['date'] == '12/11/2023'].iloc[0].date()}")
print(f"  duplicated dates: {naive_dates.duplicated().sum()}")
print(f"  gaps between consecutive rows that are not 1 day: {sorted(steps[(steps != 1) & steps.notna()].astype(int).tolist())}")

# 2) Values: count recorded entries that coercion throws away.
lost = {}
for col in VALUE_COLUMNS:
    present = naive[col].notna()
    numeric = pd.to_numeric(naive[col], errors="coerce").notna()
    lost[col] = naive.loc[present & ~numeric, col].tolist()
print("\npd.to_numeric(errors='coerce') turns these recorded values into NaN:")
for col, values in lost.items():
    print(f"  {col:<22} {len(values)} lost  {values}")
""")
interp("naive")

md(r"""
### The parser: one rule for each problem

`DailyLogParser` has a named rule for each kind of messy value I found in the file. Every cell it parses keeps the name of the rule that handled it, so the audit table below comes straight from the parser. 

**Dates.** Three formats show up. `2023-03-18` and `2023/07/27` can only mean one thing. For dates with the year at the end, I read them day-first. My evidence is the four dates where the first number is bigger than 12 (`19/03/2023`, `30/09/2024`, `25/02/2025`, `17/03/2025`). Those can only be day-first, which supports reading this format day-first. The only truly ambiguous one is `12/11/2023`, and the loader double-checks it: read as 12 November, it fits exactly between the 11th and the 13th. 

**Values.** These are number words (`"seven"`), digits with extra spaces (`" 2 "`), unit text (`"0 encounter(s)"`), fractions of the scale (`"4/5"`, `"3/10"`) and one label (`"Fair"`, which my codebook defines as sleep quality 3). I'm strict about two of these. A unit only counts if it belongs to that column (sessions for exercise, encounters for socializing), and a fraction only counts if the bottom number is that column's maximum. Anything else gets marked `unparseable` instead of guessed.
""")

code(r"""
class DailyLogParser:
    # Converts raw text cells into numbers and names the rule that was applied.

    NUMBER_WORDS = {w: i for i, w in enumerate(
        ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"])}
    CODEBOOK_LABELS = {
        "sleep_adequacy": {"nowhere near enough": 1, "insufficient": 2, "somewhat enough": 3,
                           "mostly enough": 4, "fully enough": 5},
        "sleep_quality": {"very poor": 1, "poor": 2, "fair": 3, "good": 4, "excellent": 5},
    }
    UNIT_WORDS = {"exercise_frequency": "session", "socializing_frequency": "encounter"}
    SCALE_MAX = {"sleep_adequacy": 5, "sleep_quality": 5, "anxiety_level": 10}

    @staticmethod
    def parse_date(text):
        # Returns (Timestamp, rule). Raises on any format not seen in the journal.
        t = text.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", t):
            return pd.Timestamp(datetime.strptime(t, "%Y-%m-%d")), "iso"
        if re.fullmatch(r"\d{4}/\d{2}/\d{2}", t):
            return pd.Timestamp(datetime.strptime(t, "%Y/%m/%d")), "year_first_slash"
        m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", t)
        if m:
            rule = "day_first_slash" if int(m[1]) > 12 else "ambiguous_read_day_first"
            return pd.Timestamp(datetime.strptime(t, "%d/%m/%Y")), rule
        raise ValueError(f"Unrecognised date format: {text!r}")

    @classmethod
    def parse_value(cls, text, column):
        # Returns (float or NaN, rule).
        t = text.strip()
        low = t.lower()
        if low == "":
            return np.nan, "blank"
        if low in {"n/a", "na"}:
            return np.nan, "na_marker"
        if re.fullmatch(r"-?\d+", t):
            return float(t), ("padded_integer" if t != text else "integer")
        if low in cls.NUMBER_WORDS:
            return float(cls.NUMBER_WORDS[low]), "number_word"
        if low in cls.CODEBOOK_LABELS.get(column, {}):
            return float(cls.CODEBOOK_LABELS[column][low]), "codebook_label"
        m = re.fullmatch(r"(\d+)\s*([a-z]+)\(s\)", low)
        if m and cls.UNIT_WORDS.get(column) == m[2]:
            return float(m[1]), "unit_suffix"
        m = re.fullmatch(r"(\d+)/(\d+)", t)
        if m and cls.SCALE_MAX.get(column) == int(m[2]):
            return float(m[1]), "fraction_of_scale"
        return np.nan, "unparseable"
""")

md(r"""
Before I run this on 6,900 measurement cells, plus the dates, I test it on one example of each pattern. I also include a few inputs it should *refuse*, like a socializing unit in the exercise column. These refusal cases check that the parser follows the column definitions rather than accepting any number it finds.
""")

code(r"""
P = DailyLogParser
checks = [
    (P.parse_value("4", "sleep_quality"), (4.0, "integer")),
    (P.parse_value(" 2 ", "sleep_adequacy"), (2.0, "padded_integer")),
    (P.parse_value("seven", "anxiety_level"), (7.0, "number_word")),
    (P.parse_value("Fair", "sleep_quality"), (3.0, "codebook_label")),
    (P.parse_value("0 encounter(s)", "socializing_frequency"), (0.0, "unit_suffix")),
    (P.parse_value("0 session(s)", "exercise_frequency"), (0.0, "unit_suffix")),
    (P.parse_value("4/5", "sleep_quality"), (4.0, "fraction_of_scale")),
    (P.parse_value("3/10", "anxiety_level"), (3.0, "fraction_of_scale")),
    (P.parse_value("-1", "exercise_frequency"), (-1.0, "integer")),  # parsed; rejected later by range
    (P.parse_value("1 encounter(s)", "exercise_frequency")[1], "unparseable"),  # wrong unit
    (P.parse_value("4/5", "anxiety_level")[1], "unparseable"),                  # wrong scale
    (P.parse_value("N/A", "sleep_adequacy")[1], "na_marker"),
    (P.parse_value("", "sleep_adequacy")[1], "blank"),
    (P.parse_date("19/03/2023"), (pd.Timestamp("2023-03-19"), "day_first_slash")),
    (P.parse_date("12/11/2023"), (pd.Timestamp("2023-11-12"), "ambiguous_read_day_first")),
    (P.parse_date("2023/07/27"), (pd.Timestamp("2023-07-27"), "year_first_slash")),
]
for got, expected in checks:
    assert got == expected, (got, expected)
print(f"All {len(checks)} parser checks passed.")
""")

md(r"""
### Loading every cell through the parser

`DailyLogLoader` reads the file with `dtype=str` and `keep_default_na=False`, so pandas doesn't convert anything by itself. Even `N/A` comes in as text, which means I can count it. After parsing, the loader checks that the dates are unique, in order, and cover every single day. If any date was misread, this check fails.
""")

code(r"""
class DailyLogLoader:
    # Reads the journal CSV as text, parses it, and verifies the daily calendar.

    def __init__(self, path, value_columns, parser=DailyLogParser):
        self.path = Path(path)
        self.value_columns = value_columns
        self.parser = parser
        self.raw = None
        self.audit = None

    def load(self):
        self.raw = pd.read_csv(self.path, dtype=str, keep_default_na=False)
        records, audit = [], []
        for _, row in self.raw.iterrows():
            date, date_rule = self.parser.parse_date(row["date"])
            record = {"date": date}
            audit.append({"date": date, "column": "date", "raw": row["date"],
                          "parsed": date.date().isoformat(), "rule": date_rule})
            for col in self.value_columns:
                value, rule = self.parser.parse_value(row[col], col)
                record[col] = value
                audit.append({"date": date, "column": col, "raw": row[col], "parsed": value, "rule": rule})
            records.append(record)
        self.audit = pd.DataFrame(audit)
        df = pd.DataFrame(records).set_index("date")
        self._verify_calendar(df)
        return df

    @staticmethod
    def _verify_calendar(df):
        expected = pd.date_range(df.index.min(), df.index.max(), freq="D")
        assert df.index.is_unique, "duplicate dates after parsing"
        assert df.index.is_monotonic_increasing, "dates out of order after parsing"
        assert len(df) == len(expected) and (df.index == expected).all(), "calendar has gaps"
        print(f"Calendar verified: {len(df)} consecutive days, "
              f"{df.index.min().date()} to {df.index.max().date()}, no duplicates or gaps.")


loader = DailyLogLoader(DATA_RAW, VALUE_COLUMNS)
parsed = loader.load()
parsed.head()
""")

md(r"""
### Which rule handled each cell

Each row of this table is a column from my journal, and each number is how many cells a rule handled. The rules other than plain-integer parsing show what was recovered or normalized. Padded integers already survive numeric coercion; not every normalization recovers a lost value.
""")

code(r"""
audit = loader.audit
rule_order = ["iso", "year_first_slash", "day_first_slash", "ambiguous_read_day_first",
              "integer", "padded_integer", "number_word", "codebook_label", "unit_suffix",
              "fraction_of_scale", "blank", "na_marker", "unparseable"]
rule_table = (pd.crosstab(audit["column"], audit["rule"])
                .reindex(index=["date"] + VALUE_COLUMNS)
                .reindex(columns=[r for r in rule_order if r in audit["rule"].unique()])
                .fillna(0).astype(int))
display(rule_table)

assert (audit["rule"] == "unparseable").sum() == 0, "some cells matched no rule"
recovered = audit[audit["rule"].isin(["padded_integer", "number_word", "codebook_label",
                                      "unit_suffix", "fraction_of_scale",
                                      "year_first_slash", "day_first_slash", "ambiguous_read_day_first"])]
print(f"Cells needing a non-default rule: {len(recovered)} · unparseable cells: 0")
print("\nEvery recovered cell, for inspection:")
display(recovered.assign(date=recovered["date"].dt.date)
                 .sort_values(["column", "date"])
                 .reset_index(drop=True))
""")
interp("audit")

md(r"""
### Values that parse fine but can't be true

Parsing turns text into numbers, but it can't tell me whether a number makes sense. My codebook defines each scale and says anything outside it is a recording mistake, so `DataCleaner` marks those values as missing. I decided **not** to clip them to the nearest valid value. If I turned an anxiety of 11 into a 10, I'd be making up a rating I never gave, and I'd also be giving the most extreme value extra weight. Marking it as missing is more honest. Later, missing predictors may be filled inside each training fold. Missing target ratings will be excluded after forecast alignment, never imputed.
| Column | Valid values | Where the rule comes from |
|---|---|---|
| `sleep_adequacy`, `sleep_quality` | whole numbers 1–5 | the codebook scale |
| `exercise_frequency` | whole numbers 0–2 | the codebook lists 0, 1 or 2 sessions |
| `socializing_frequency` | whole numbers ≥ 0 | it's a count, and the codebook gives no maximum |
| `anxiety_level` | whole numbers 0–10 | the codebook scale |
""")

code(r"""
class DataCleaner:
    # Applies the codebook's valid ranges; logs and blanks every violation.

    VALID_RANGES = {
        "sleep_adequacy": (1, 5),
        "sleep_quality": (1, 5),
        "exercise_frequency": (0, 2),
        "socializing_frequency": (0, None),
        "anxiety_level": (0, 10),
    }

    def __init__(self, valid_ranges=None):
        self.valid_ranges = valid_ranges or self.VALID_RANGES
        self.rejected = None

    def clean(self, df):
        out = df.copy()
        rejected = []
        for col, (low, high) in self.valid_ranges.items():
            values = out[col]
            bad = values.notna() & ((values < low) | (values % 1 != 0))
            if high is not None:
                bad |= values.notna() & (values > high)
            for date, value in values[bad].items():
                rejected.append({"date": date.date(), "column": col, "value": value,
                                 "valid range": f"{low}–{high if high is not None else '∞'}"})
            out.loc[bad, col] = np.nan
        self.rejected = pd.DataFrame(rejected)
        return out


cleaner = DataCleaner()
clean = cleaner.clean(parsed)
display(cleaner.rejected)
""")
interp("ranges")

md(r"""
### How many values survive each step

I never drop a whole day, because a day with one bad value still has four good ones.
""")

code(r"""
def usable_counts(frame):
    return frame[VALUE_COLUMNS].notna().sum()

stages = pd.DataFrame({
    "recorded (non-blank, non-N/A)": (loader.audit.query("column != 'date'")
                                       .groupby("column")["rule"]
                                       .apply(lambda r: (~r.isin(["blank", "na_marker"])).sum())
                                       .reindex(VALUE_COLUMNS)),
    "naive to_numeric": pd.Series({c: pd.to_numeric(naive[c], errors="coerce").notna().sum()
                                   for c in VALUE_COLUMNS}),
    "after DailyLogParser": usable_counts(parsed),
    "after DataCleaner": usable_counts(clean),
})
stages.loc["total"] = stages.sum()
display(stages)

fully_blank = clean[VALUE_COLUMNS].isna().all(axis=1)
complete = clean[VALUE_COLUMNS].notna().all(axis=1)
print(f"Days in calendar:          {len(clean)}")
print(f"Days with all five values: {complete.sum()}  ({complete.mean():.1%})")
print(f"Days with no values:       {fully_blank.sum()}  -> {', '.join(str(d.date()) for d in clean.index[fully_blank])}")
print(f"Days missing anxiety:      {clean['anxiety_level'].isna().sum()}")

clean.to_csv(DATA_PROCESSED / "anxiety_clean.csv")
print(f"\nSaved cleaned data to {DATA_PROCESSED / 'anxiety_clean.csv'}")
""")
interp("summary")

# ---------------------------------------------------------------------------
# 5. Exploration
# ---------------------------------------------------------------------------
md(r"""
## 5. Exploring the data

I start by looking for patterns that should shape the forecasting setup: how long anxiety persists, how habits relate to the ratings, and how the series changes over time.

### 5.1 How does my anxiety change over time?

If my anxiety jumped around randomly from day to day, that day's habits would be the obvious thing to look at. If it moves in streaks instead, my recent anxiety is probably the strongest predictor, and that's what any habit-based model has to beat.
""")

code(r"""
anx = clean["anxiety_level"]
rolling = anx.rolling(7, min_periods=4).mean()
HIGH = 6

fig, ax = plt.subplots(figsize=(14, 4.2))
ax.plot(anx.index, anx, color=BLUE_LIGHT, linewidth=0.8, label="Daily rating")
ax.plot(rolling.index, rolling, color=BLUE, linewidth=2, label="7-day rolling mean")
ax.axhline(HIGH, color=MUTED, linewidth=1, linestyle="--", label=f"High-anxiety threshold ({HIGH})")
ax.set_ylim(-0.3, 12.2)
ax.set_yticks(range(0, 11, 2))
ax.set_ylabel("Evening anxiety (0–10)")
ax.set_title("My evening anxiety, January 2023 – October 2026")
ax.legend(loc="upper left", ncol=3)
plt.tight_layout()
plt.show()

# High-anxiety episodes: runs of at least 2 consecutive days rated >= HIGH.
high = (anx >= HIGH).astype(float).where(anx.notna())
run_id = (high != high.shift()).cumsum()
runs = high.groupby(run_id).agg(["first", "size"])
episodes = runs[(runs["first"] == 1) & (runs["size"] >= 2)]["size"]
print(f"Days rated >= {HIGH}: {int(high.sum())} of {int(high.notna().sum())} ({high.mean():.1%})")
print(f"Episodes (>= 2 consecutive high days): {len(episodes)} · "
      f"median length {episodes.median():.0f} days · longest {episodes.max()} days")

by_year = pd.DataFrame({
    "days rated": anx.groupby(anx.index.year).count(),
    "mean anxiety": anx.groupby(anx.index.year).mean().round(2),
    f"share of rated days >= {HIGH}": high.groupby(anx.index.year).mean().round(3),
})
by_year.index.name = "year"
display(by_year)
""")
interp("timeseries")

md(r"""
### 5.2 How much does anxiety carry over from one day to the next?

To measure this I use **autocorrelation**. At lag *k*, it's the correlation between my anxiety on a given day and my anxiety *k* days earlier: $$\rho_k = \operatorname{corr}(a_t,\ a_{t-k})$$

A large $\rho_1$ would make yesterday's rating a useful candidate predictor. The baseline comparisons will show how well it actually forecasts. I report descriptive correlations without a significance band; inference would need to account for temporal dependence.
""")

code(r"""
lags = range(1, 22)
acf = pd.Series({k: anx.autocorr(lag=k) for k in lags})

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.vlines(acf.index, 0, acf.values, color=BLUE, linewidth=2)
ax.scatter(acf.index, acf.values, color=BLUE, s=36, zorder=3, edgecolor=SURFACE, linewidth=1.5)
ax.axhline(0, color=MUTED, linewidth=0.8)
for k in (1, 7, 14):
    ax.annotate(f"{acf[k]:.2f}", (k, acf[k]), textcoords="offset points", xytext=(0, 7),
                ha="center", fontsize=8.5, color=INK_2)
ax.set_xticks(list(lags))
ax.set_xlabel("Lag (days)")
ax.set_ylabel("Autocorrelation")
ax.set_title("Anxiety autocorrelation: how much today resembles k days ago")
plt.tight_layout()
plt.show()

print("Autocorrelation at selected lags:", {k: round(acf[k], 3) for k in (1, 2, 3, 7, 14, 21)})
print("Observed pairs:", {k: int((anx.notna() & anx.shift(k).notna()).sum()) for k in (1, 3, 7, 14)})
""")
interp("acf")

md(r"""
### 5.3 What do the values look like?

How spread out a variable is limits what a model can learn from it. A measurement that rarely changes gives the model little opportunity to learn how different values relate to anxiety, even if the underlying habit matters in my life.
""")

code(r"""
labels = {"sleep_adequacy": "Sleep adequacy (1–5)", "sleep_quality": "Sleep quality (1–5)",
          "exercise_frequency": "Exercise sessions", "socializing_frequency": "Social encounters",
          "anxiety_level": "Evening anxiety (0–10)"}
fig = plt.figure(figsize=(10, 9))
distribution_grid = fig.add_gridspec(3, 2)
axes = [fig.add_subplot(distribution_grid[0, 0]), fig.add_subplot(distribution_grid[0, 1]),
        fig.add_subplot(distribution_grid[1, 0]), fig.add_subplot(distribution_grid[1, 1]),
        fig.add_subplot(distribution_grid[2, :])]
for ax, col in zip(axes, VALUE_COLUMNS):
    counts = clean[col].value_counts().sort_index()
    ax.bar(counts.index.astype(int), counts.values, color=BLUE, width=0.75)
    ax.set_title(labels[col], fontsize=10.5)
    ax.set_xticks(counts.index.astype(int))
    ax.grid(axis="x", visible=False)
    ax.text(0.98, 0.97, f"missing: {clean[col].isna().sum()}", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=INK_2)
for ax in axes:
    ax.set_ylabel("Recorded days")
fig.suptitle("How often each value was recorded", x=0.01, ha="left", fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2)
plt.show()

display(clean[VALUE_COLUMNS].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2))
""")
interp("distributions")

md(r"""
<a id="section-54"></a>

### 5.4 Do habits tell me about tomorrow, or mainly about the same evening?

A strong same-evening relationship is not enough to answer my forecasting question. I first compare average anxiety at each habit level, then check whether a next-evening association remains when comparing days with the same current anxiety rating.

**Comparing the two evenings.** Each panel shows one habit recorded on day $t$:

- **Blue circles:** average anxiety that evening, $a_t$.
- **Orange squares:** average anxiety the next evening, $a_{t+1}$.

Both use the same anxiety scale. Under each habit level, I report the number of ratings behind the blue and orange averages separately. Missing values are excluded from each average, so their sample counts can differ. Lines connect observed levels to make the pattern easier to follow; they are not fitted models or uncertainty intervals. Sleep on day $t$ describes the preceding night. Exercise and socializing refer to day $t$, without timestamps that establish their order relative to anxiety. Socializing levels 4 and 5 are combined as **4+ for this display only**.
""")

code(r"""
HABITS = ["sleep_adequacy", "sleep_quality", "exercise_frequency", "socializing_frequency"]
habit_axes = {
    "sleep_adequacy": ("Sleep adequacy", "1 = nowhere near enough · 5 = fully enough"),
    "sleep_quality": ("Sleep quality", "1 = very poor · 5 = excellent"),
    "exercise_frequency": ("Exercise", "Separate sessions that day"),
    "socializing_frequency": ("Socializing", "In-person encounters that day · 4+ grouped"),
}
next_anx = anx.shift(-1)  # intact daily calendar: next row really is tomorrow

level_tables = {}
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
for ax, col in zip(axes.flat, HABITS):
    level = clean[col].clip(upper=4) if col == "socializing_frequency" else clean[col]
    table = (pd.DataFrame({"level": level, "same": anx, "next": next_anx})
               .groupby("level")
               .agg(same_n=("same", "count"), next_n=("next", "count"),
                    same_mean=("same", "mean"), next_mean=("next", "mean")))
    table.index = table.index.astype(int)
    title, xlabel = habit_axes[col]
    level_tables[title] = table

    ax.plot(table.index, table["same_mean"], color=BLUE, marker="o", markersize=7)
    ax.plot(table.index, table["next_mean"], color=ORANGE, marker="s", markersize=6,
            linestyle="--")
    for x in (table.index[0], table.index[-1]):
        series = sorted(["same_mean", "next_mean"], key=lambda name: table.loc[x, name], reverse=True)
        for name, offset in zip(series, [11, -17]):
            ax.annotate(f"{table.loc[x, name]:.1f}", (x, table.loc[x, name]),
                        xytext=(0, offset), textcoords="offset points", ha="center", fontsize=10,
                        color=BLUE if name == "same_mean" else ORANGE)
    tick_labels = []
    for level, row in table.iterrows():
        label = "4+" if col == "socializing_frequency" and level == 4 else str(level)
        tick_labels.append(f"{label}\n{int(row['same_n'])} / {int(row['next_n'])}")
    ax.set_xticks(table.index, tick_labels, fontsize=9)
    ax.set_xlim(table.index.min() - 0.35, table.index.max() + 0.35)
    ax.set_ylim(0, 10)
    ax.set_yticks(range(0, 11, 2))
    ax.set_title(title, pad=12)
    ax.set_xlabel(xlabel, labelpad=10, fontsize=10)
    ax.set_ylabel("Average evening anxiety (0–10)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0, pad=8)

handles = [Line2D([], [], color=BLUE, marker="o", label="Same evening"),
           Line2D([], [], color=ORANGE, marker="s", linestyle="--", label="Next evening")]
fig.suptitle("How anxiety varies across habit levels", x=0.08, y=0.98, ha="left",
             fontsize=16, weight="bold", color=INK)
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.07, 0.95), ncol=2)
fig.text(0.08, 0.025, "Below each level: number of same-evening / next-evening ratings. Averages describe this dataset.",
         fontsize=9, color=INK_2)
fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.13, hspace=0.58, wspace=0.18)
plt.show()

level_summary = pd.concat(level_tables, names=["habit", "level"])
display(level_summary.rename(columns={"same_n": "same-evening n", "next_n": "next-evening n",
                                       "same_mean": "same-evening mean", "next_mean": "next-evening mean"})
                     .round(2))
""")
interp("levels")

md(r"""
**Comparing days with the same anxiety rating today.**

Sleep relates to today's rating, and today's rating relates to tomorrow's. To describe how the habit–tomorrow association changes when today's rating is held fixed, I group days by $a_t$ and calculate a **Spearman correlation** inside each group. Spearman correlates ranks, so it does not require equal spacing between habit ratings. For each habit, I retain groups with at least 20 complete day-pairs and variation in both the habit and tomorrow's rating. The cutoff is a practical choice for this exploration, not a significance threshold. I then calculate:
$$r_{\mathrm{within}}=\frac{\sum_{g\in G}n_g\,r_{s,g}}{\sum_{g\in G}n_g},$$
where $g$ is today's anxiety rating, $n_g$ is the group's size and $r_{s,g}$ is its Spearman correlation. The left panel pools those **same retained observations**; the right panel averages their within-group correlations. Using the same days prevents group exclusions from changing the comparison's sample. This weighted summary describes the groups; it is not a standard partial correlation, a conditional-independence test or a causal estimate. Opposite group correlations can also cancel in an average. I report the counts and excluded groups below, without significance bands.
""")

code(r"""
def within_today_spearman(habit, min_days=20):
    pairs = pd.DataFrame({"habit": habit, "today": anx, "tomorrow": next_anx}).dropna()
    if pairs.empty:
        raise ValueError("No complete day-pairs")
    details = []
    for rating, group in pairs.groupby("today"):
        reason = ("too few pairs" if len(group) < min_days else
                  "constant habit" if group["habit"].nunique() < 2 else
                  "constant tomorrow" if group["tomorrow"].nunique() < 2 else "retained")
        rho = group["habit"].corr(group["tomorrow"], method="spearman") if reason == "retained" else np.nan
        details.append({"today": int(rating), "pairs": len(group), "rho": rho, "status": reason})
    groups = pd.DataFrame(details)
    kept = groups[groups["status"] == "retained"]
    if kept.empty:
        raise ValueError("No groups support a within-rating comparison")
    retained = pairs[pairs["today"].isin(kept["today"])]
    assert len(retained) == kept["pairs"].sum()
    summary = {
        "all eligible rho": pairs["habit"].corr(pairs["tomorrow"], method="spearman"),
        "pooled retained rho": retained["habit"].corr(retained["tomorrow"], method="spearman"),
        "within-group rho": np.average(kept["rho"], weights=kept["pairs"]),
        "eligible pairs": len(pairs), "retained pairs": len(retained),
        "rows without complete pair": len(habit) - len(pairs),
        "pairs in excluded groups": len(pairs) - len(retained),
        "coverage (%)": 100 * len(retained) / len(pairs),
    }
    return summary, groups


summaries, group_tables = {}, {}
for col in HABITS:
    name = habit_axes[col][0]
    summaries[name], group_tables[name] = within_today_spearman(clean[col])
check = pd.DataFrame.from_dict(summaries, orient="index")
check.index.name = "habit"
display(check[["all eligible rho", "pooled retained rho", "within-group rho"]].round(3))
count_columns = ["eligible pairs", "retained pairs", "rows without complete pair", "pairs in excluded groups"]
display(check[count_columns].astype(int).assign(coverage_pct=check["coverage (%)"].round(1)))
# Keep the full counts and exclusions available; display the group correlations compactly.
group_audit = pd.concat(group_tables, names=["habit", "group"]).droplevel("group")
group_correlations = group_audit.reset_index().pivot(index="today", columns="habit", values="rho")
display(group_correlations.reindex(columns=check.index).round(3))
print("NaN above means a group was excluded, not a zero correlation.")
display(group_audit[group_audit["status"] != "retained"].drop(columns="rho"))
""")

md(r"""
A negative bar means higher habit values tend to accompany lower anxiety the next evening; a positive bar means the reverse. The original, ungrouped socializing count is used here. Sample sizes differ slightly between habits because missing entries differ.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), sharex=True, sharey=True)
positions = np.arange(len(check))
for ax, column, title in zip(axes,
        ["pooled retained rho", "within-group rho"],
        ["A · Pool the retained days", "B · Compare within today's rating groups"]):
    values = check[column].to_numpy()
    ax.barh(positions, values, height=0.48, color=ORANGE, alpha=0.9, zorder=3)
    for y, value in zip(positions, values):
        ax.text(value + (0.02 if value >= 0 else -0.02), y, f"{value:+.3f}",
                ha="left" if value >= 0 else "right", va="center", color=INK, fontsize=11)
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.set_xlim(-0.55, 0.55)
    ax.set_xticks([-0.5, -0.25, 0, 0.25, 0.5])
    ax.set_xlabel("Spearman correlation with next-evening anxiety", labelpad=12, fontsize=9)
    ax.set_title(title, fontsize=11, pad=18)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=12)
axes[0].set_yticks(positions, check.index)
axes[0].invert_yaxis()
fig.suptitle("The next-day association is smaller within anxiety groups", x=0.14, y=0.98,
             ha="left", fontsize=15, weight="bold", color=INK)
fig.text(0.14, 0.89, "Both panels use the same days for each habit. Orange always refers to the next evening.",
         fontsize=10, color=INK_2)
fig.text(0.14, 0.025, "Descriptive correlations · no significance threshold or causal interpretation", fontsize=9, color=INK_2)
fig.subplots_adjust(left=0.14, right=0.98, top=0.73, bottom=0.19, wspace=0.15)
plt.show()
""")
interp("holdfixed")

md(r"""
### 5.5 Does the day of the week matter?

If some days of the week were reliably harder, the weekday would be an easy feature to add, since I always know it in advance.
""")

code(r"""
weekday = (pd.DataFrame({"anxiety": anx, "weekday": anx.index.day_name()})
             .groupby("weekday")["anxiety"].agg(["count", "mean", "std"])
             .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
             .round(2))
display(weekday)
spread = weekday["mean"].max() - weekday["mean"].min()
print(f"Spread between highest and lowest weekday mean: {spread:.2f} anxiety points")
""")
interp("weekday")


# ---------------------------------------------------------------------------
# 6. Features available at forecast time
# ---------------------------------------------------------------------------
md(r"""
<a id="section-6"></a>

## 6. Feature design and its choices

So far, each row has described one day. A model needs a different kind of row: **what I know tonight, paired with the anxiety rating I want to predict tomorrow**. If that pairing is wrong, a model could get an impressive score by using information that would not have been available when I needed the forecast. I will build the features myself before using any modeling library. The calculations below do not learn parameters from the data. Imputation, standardization and model fitting come later, inside the training folds.

### 6.1 Which evening does a row belong to?

I index a forecast by its **issue date** $t$, the evening when it is made. Its **target date** is $t+h$, where $h$ is the number of calendar days ahead:
$$y_t=a_{t+h},\qquad h=1\text{ for the main question.}$$

| Item | What it means for a forecast made on 30 June 2025 |
|---|---|
| Issue date $t$ | Evening of 30 June |
| Today's anxiety $a_t$ | The rating for 30 June; available under the timing assumptions |
| Today's sleep and habits | Sleep before 30 June, and exercise/socializing during 30 June |
| Seven-day window | 24–30 June, including both endpoints |
| Target $y_t$ when $h=1$ | Anxiety on the evening of 1 July |

Today's measurements are valid predictors of tomorrow under these assumptions. **Tomorrow's sleep is unavailable tonight.** A weekend flag for tomorrow is available, because it depends on the calendar rather than an unobserved measurement. Later I will split by **target date**: the example above belongs to July's validation period, even though its issue date is in June.
""")

code(r"""
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.set_xlim(-0.6, 8.1)
ax.set_ylim(-0.7, 3.2)
ax.axis("off")
for x in range(8):
    future = x == 7
    label = "t+1\n1 July" if future else f"{'t' if x == 6 else 't−' + str(6-x)}\n{24+x} June"
    ax.add_patch(FancyBboxPatch((x - 0.4, 0.35), 0.8, 0.95,
                 boxstyle="round,pad=0.03,rounding_size=0.08",
                 facecolor="#fbe7dd" if future else "#dbe8f9", edgecolor="#c9c8c3"))
    ax.text(x, 0.83, label, ha="center", va="center", fontsize=10)
ax.axvline(6.5, ymin=0.12, ymax=0.83, color=ORANGE, linestyle="--", linewidth=1.3)
ax.text(2.7, 2.85, "AVAILABLE BY TONIGHT", color=BLUE, weight="bold", ha="center", fontsize=10)
ax.text(7.15, 2.85, "PREDICT", color=ORANGE, weight="bold", ha="center", fontsize=10)
for left, y, label in [(0, 2.2, "7 calendar days"), (4, 1.65, "3 calendar days")]:
    ax.annotate("", xy=(6.3, y), xytext=(left - 0.3, y),
                arrowprops=dict(arrowstyle="|-|", color=INK_2, lw=1.2))
    ax.text((left + 6) / 2, y + 0.12, label, ha="center", fontsize=9, color=INK_2)
ax.text(6, -0.06, "Issue forecast\nafter today's log", ha="center", va="top", fontsize=9)
ax.text(7.15, -0.06, "Target rating\nnot yet observed", ha="center", va="top", fontsize=9, color=ORANGE)
ax.set_title("One forecast: use information through 30 June to predict 1 July", pad=12)
plt.tight_layout()
plt.show()
""")

md(r"""
### 6.2 What should the model remember?

I want the features to correspond to questions I can explain:

- **Anxiety history:** does today's rating already give a useful forecast, and does a recent average add context?
- **Lifestyle:** do today's habits and cumulative sleep shortfall add anything after accounting for history?
- **Calendar:** does knowing the target is on a weekend help?
- **Observation coverage:** is a summary based on a full window or only a few recorded values?

For a seven-day lookback, my core feature vector is:

$$x_t=[\underbrace{a_t,\ \bar a_{t-2:t},\ \bar a_{t-6:t}}_{\text{history}},
\underbrace{s_t,\ q_t,\ e_t,\ c_t,\ D_t}_{\text{lifestyle}},
\underbrace{\mathrm{dow}_{t+1}}_{\text{calendar}}],\qquad y_t=a_{t+1}.$$

Here $a$ is anxiety, $s$ sleep adequacy, $q$ sleep quality, $e$ exercise sessions and $c$ social encounters. The bars denote averages ending today. $D_t$ is the cumulative sleep-shortfall score defined below. For the calendar term, I represent the target weekday with a **weekend indicator**, following Section 5.5: $\mathrm{dow}_{t+1}=1$ for Saturday or Sunday and 0 otherwise. I do not encode weekdays as a numeric scale from 0 to 6, which would impose an arbitrary ordering on a linear model.
 Those are nine core features. I keep eight supporting columns to describe missing measurements: five current missingness flags, two coverage fractions for anxiety's rolling means, and one missing-input companion to $D_t$. The actual model input is $\tilde x_t=[x_t,\mathbf m_t]$, with 17 columns in this starting configuration. That distinction makes the equation match the code instead of hiding extra inputs. 

**Why not just use the raw same-day rows?** Pairing today's habits with today's anxiety would answer a same-evening question. Including today's anxiety as both predictor and target would simply give the answer away. For my next-day question, I keep today's raw measurements but move the target to tomorrow. I also add recent summaries because one rating does not describe the preceding week. Tomorrow's measurements remain unavailable and are excluded. 

**Days and lags are different.** A three-day window includes $t-2,t-1,t$: it reaches back two days. For a measurement $v$, I average only its observed entries in that trailing window:
$$\bar v_{k,t}=\frac{\sum_{j=0}^{k-1}I_{t-j}v_{t-j}}{\sum_{j=0}^{k-1}I_{t-j}},
\qquad C_{k,t}=\frac{1}{k}\sum_{j=0}^{k-1}I_{t-j},$$
where $I_u=1$ when $v_u$ is observed and 0 otherwise; the numerator sums only observed values. If none are observed, the mean stays missing. For example, ratings `[2, missing, 4]` give mean 3 and coverage $2/3$. The mean alone would hide how little was recorded. All windows end at $t$; none are centered on it. The lookback argument $k$ sets the maximum rolling window. I include the standard windows 3 and 7 when they fit, plus $k$ itself if it is greater than one. Thus $k=1$ adds no rolling summaries, $k=3$ adds three-day summaries, and $k=14$ adds 3-, 7- and 14-day summaries. The cumulative sleep score below has its own memory setting. I start with seven days and test that choice in the later window comparison.
""")

md(r"""
### 6.3 A cumulative sleep-shortfall score

A rolling mean treats all days inside a window equally and forgets a day as soon as it falls outside. I also want a candidate that gives a low sleep-adequacy rating some weight for several subsequent days. I construct:

$$z_t=\max(0,3-s_t),\qquad D_t=\lambda D_{t-1}+z_t,\qquad 0<\lambda<1.$$

Ratings 1 and 2 contribute 2 and 1 points; ratings 3–5 contribute zero. The threshold 3 is a design choice. This arithmetic treats steps in an ordinal rating as comparable, so **$D_t$ is a constructed score, not physiological sleep debt or hours of lost sleep**. Each day's contribution is multiplied by $\lambda$ again on the next day. After $r$ days it has weight $\lambda^r$, giving the half-life:

$$r_{1/2}=\frac{\log(0.5)}{\log(\lambda)}.$$

I fix $\lambda=0.8$ for the calculations and modeling experiments. I do not tune it in this notebook. A higher value forgets more slowly; whether that helps needs development-data evaluation. The recurrence is also separate from the finite lookback $k$, so window experiments should hold it fixed or exclude this feature. 

**Missing sleep and initialization.** I initialize $D$ to zero before the first date, because earlier ratings are unavailable. When sleep is missing, I add no *observed* shortfall and let the old score decay. This is not evidence that the missing night was adequate. To make that distinction visible, I also track:

$$M_t=\lambda M_{t-1}+\mathbb{1}[s_t\text{ is missing}],\qquad M_{\text{before start}}=0.$$

$M_t$ records how much recent input is unknown. Under the chosen zero initialization, each missing rating could add 0–2 shortfall points, so its unobserved contribution to the score is between 0 and $2M_t$. That is a bound from the codebook, not a confidence interval. Neither score reconstructs unobserved history before this file begins.
""")

code(r"""
def sleep_shortfall_features(adequacy, decay):
    # Accumulate observed shortfalls and track the decayed missing-input weight.
    if not 0 < decay < 1:
        raise ValueError("decay must be strictly between 0 and 1")
    shortfall, missing_weight = 0.0, 0.0
    rows = []
    for value in adequacy:
        missing = pd.isna(value)
        contribution = 0.0 if missing else max(0.0, 3.0 - value)
        shortfall = decay * shortfall + contribution
        missing_weight = decay * missing_weight + float(missing)
        rows.append((shortfall, missing_weight))
    return pd.DataFrame(rows, index=adequacy.index,
                        columns=["sleep_shortfall", "sleep_shortfall_missing_weight"])


SLEEP_DECAY = 0.8  # fixed design choice throughout; not tuned
half_life = np.log(0.5) / np.log(SLEEP_DECAY)
print(f"λ = {SLEEP_DECAY}: half-life = {half_life:.2f} days")

# A constructed example isolates the calculation; these are not observed outcomes.
example_days = pd.RangeIndex(1, 15, name="day")
one_low_night = pd.Series([1] + [3] * 13, index=example_days)
three_low_nights = pd.Series([1] * 3 + [3] * 11, index=example_days)
one_score = sleep_shortfall_features(one_low_night, SLEEP_DECAY)["sleep_shortfall"]
three_score = sleep_shortfall_features(three_low_nights, SLEEP_DECAY)["sleep_shortfall"]

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(example_days, one_score, color=BLUE, marker="o", label="One rating of 1, then ratings of 3")
ax.plot(example_days, three_score, color=ORANGE, marker="s", label="Three ratings of 1, then ratings of 3")
ax.set_xticks(range(1, 15))
ax.set_xlabel("Day of the constructed example")
ax.set_ylabel("Observed shortfall score")
ax.set_title("What accumulation means: repeated low ratings add to what remains")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, 6.2)
plt.tight_layout()
plt.show()

display(pd.DataFrame({"adequacy": [1, 2, np.nan, 4],
                      **sleep_shortfall_features(pd.Series([1, 2, np.nan, 4]), 0.5).to_dict("list")})
          .rename_axis("example step (starting at 0)"))
""")
interp("shortfall_example")

md(r"""
### 6.4 Build the features once, with explicit rules

`FeatureBuilder(lookback, horizon, sleep_decay)` applies those definitions to the intact daily calendar. I keep its work separate from fitting a model:
1. Verify the calendar, then calculate current values, trailing summaries and the two sleep scores.
2. Align the target by shifting anxiety backward $h$ rows. For this verified calendar, that is exactly $h$ days.
3. Return features, targets and alignment metadata separately. Target dates and target availability are never predictor columns.

The builder also records each feature's **domain**. A sleep ablation must remove both sleep ratings, their missingness flags, and both cumulative features. Removing just one sleep column would leave related information behind. I support positive forecast horizons here, including one and three days. A same-day task ($h=0$) needs a separate issue-time definition and must exclude the target rating itself. Rejecting it here avoids accidentally presenting today's anxiety as a prediction of itself.
""")

code(r"""
class FeatureBuilder:
    # Deterministic feature construction: no fitting, filling, scaling or row removal.
    VARIABLES = {
        "anxiety_level": ("anxiety", "history"),
        "sleep_adequacy": ("sleep_adequacy", "sleep"),
        "sleep_quality": ("sleep_quality", "sleep"),
        "exercise_frequency": ("exercise", "exercise"),
        "socializing_frequency": ("socializing", "socializing"),
    }

    def __init__(self, lookback=7, horizon=1, sleep_decay=0.8):
        for name, value in [("lookback", lookback), ("horizon", horizon)]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 < sleep_decay < 1:
            raise ValueError("sleep_decay must be strictly between 0 and 1")
        self.lookback, self.horizon, self.sleep_decay = lookback, horizon, sleep_decay
        self.windows = sorted({w for w in (3, 7, lookback) if 1 < w <= lookback})

    def build(self, daily):
        if not isinstance(daily.index, pd.DatetimeIndex) or daily.empty:
            raise ValueError("Expected a nonempty daily DatetimeIndex")
        expected = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        if not daily.index.equals(expected):
            raise ValueError("Expected unique, ordered, consecutive calendar dates")
        daily = daily.copy()
        daily.index = daily.index.rename("forecast_date")
        features, descriptions = pd.DataFrame(index=daily.index), []

        def add(name, values, domain, meaning):
            features[name] = values
            descriptions.append({"feature": name, "domain": domain, "meaning": meaning})

        for column, (name, domain) in self.VARIABLES.items():
            values = daily[column]
            add(f"{name}_today", values, domain, "Recorded value on issue date")
            add(f"{name}_missing_today", values.isna().astype(float), domain,
                "1 if today's value is missing; 0 otherwise")

        anxiety = daily["anxiety_level"]
        for window in self.windows:
            trailing = anxiety.rolling(window, min_periods=1, center=False)
            add(f"anxiety_mean_{window}d", trailing.mean(), "history",
                f"Observed anxiety mean over {window} calendar days through issue date")
            add(f"anxiety_observed_{window}d", trailing.count() / window, "history",
                f"Fraction of anxiety ratings observed in the {window}-day window")

        sleep_scores = sleep_shortfall_features(daily["sleep_adequacy"], self.sleep_decay)
        add("sleep_shortfall", sleep_scores["sleep_shortfall"], "sleep",
            f"Observed shortfall accumulation; threshold 3, decay {self.sleep_decay}")
        add("sleep_shortfall_missing_weight", sleep_scores["sleep_shortfall_missing_weight"],
            "sleep", "Decayed weight of missing sleep-adequacy inputs")

        target_dates = daily.index + pd.Timedelta(days=self.horizon)
        add("target_is_weekend", (target_dates.dayofweek >= 5).astype(float), "calendar",
            "1 if target date is Saturday or Sunday; known at issue time")
        target = daily["anxiety_level"].shift(-self.horizon).rename("target_anxiety")
        alignment = pd.DataFrame({
            "target_date": target_dates,
            "full_window": np.arange(len(daily)) >= self.lookback - 1,
            "target_in_calendar": target_dates.isin(daily.index),
        }, index=daily.index)
        self.feature_dictionary = pd.DataFrame(descriptions).set_index("feature")
        return features, target, alignment
""")

md(r"""
### Data dictionary for the starting feature set

These names are the actual columns used in the code. The core nine correspond to the underbraced equation. 
| Symbol / role | Code columns | Meaning |
|---|---|---|
| $a_t$ | `anxiety_today` | Anxiety on the forecast issue date |
| $\bar a_{t-2:t}$ | `anxiety_mean_3d` | Mean observed anxiety over today and the preceding two calendar days |
| $\bar a_{t-6:t}$ | `anxiety_mean_7d` | Mean observed anxiety over today and the preceding six calendar days |
| $s_t, q_t$ | `sleep_adequacy_today`, `sleep_quality_today` | Ratings for the night preceding the issue date |
| $e_t, c_t$ | `exercise_today`, `socializing_today` | Sessions and encounters on the issue date |
| $D_t$ | `sleep_shortfall` | Accumulated observed adequacy shortfalls, in rating-score units |
| $\mathrm{dow}_{t+1}$ | `target_is_weekend` | 1 for a weekend target date, 0 otherwise |
| Five current missingness flags | `*_missing_today` | 1 when a current measurement is absent; 0 when recorded |
| Two history-coverage fractions | `anxiety_observed_3d`, `anxiety_observed_7d` | Proportion of each anxiety window actually recorded |
| Missing sleep-input weight | `sleep_shortfall_missing_weight` | Decayed weight of unrecorded sleep adequacy |

This gives **9 core + 8 supporting = 17 candidate features**. Today's rating and overlapping averages are correlated; more columns do not automatically mean a better forecast. No feature has been selected because of a model score yet.
""")

code(r"""
builder = FeatureBuilder(lookback=7, horizon=1, sleep_decay=SLEEP_DECAY)
all_features, all_targets, alignment = builder.build(clean)
feature_dictionary = builder.feature_dictionary.copy()
assert all_features.shape[1] == 17  # nine core features and eight missingness/coverage columns
assert feature_dictionary.index.is_unique
assert feature_dictionary.index.equals(all_features.columns)
assert {"target_anxiety", "target_date", "target_in_calendar", "full_window"}.isdisjoint(all_features.columns)

domain_summary = feature_dictionary.groupby("domain", sort=False).size().to_frame("candidate features")
display(domain_summary)
print(f"Full calendar matrix: {all_features.shape[0]:,} rows × {all_features.shape[1]} features")
print("Target and alignment metadata are stored separately from the feature matrix.")

# One actual row makes the notation concrete, without fitting or scoring a model.
example_date = pd.Timestamp("2025-06-30")
print(f"\nIssue date: {example_date.date()} · target date: {alignment.loc[example_date, 'target_date'].date()}")
display(all_features.loc[[example_date], ["anxiety_today", "anxiety_mean_3d", "anxiety_mean_7d",
                                         "sleep_adequacy_today", "sleep_shortfall", "target_is_weekend"]].round(3))
""")

md(r"""
### 6.5 Check the timing and arithmetic before trusting the matrix

Before fitting anything, I check that each row contains tonight's information paired with tomorrow's target. A one-day shift in the wrong direction could give me convincing scores for the wrong problem.

I start with a small example I can calculate by hand, then check the full dataset:

- Calculate the rolling means, coverage and sleep score, including a missing measurement.
- Check the target dates for one- and three-day forecasts. An unrecorded target must stay missing.
- Make sure the builder rejects a missing, duplicated or reordered calendar date.
- Change the measurements after a cutoff and rebuild. Features on or before that cutoff should stay exactly the same. Building from just the available prefix should give the same earlier features too.
- Change a measurement available tonight and check that tonight's feature responds. Otherwise the previous check could pass simply because the builder ignored its inputs.
""")

code(r"""
# A deliberately small example that can be checked by hand.
toy_dates = pd.date_range("2024-01-01", periods=8, freq="D")
toy = pd.DataFrame({
    "anxiety_level": [1, 2, np.nan, 4, 5, 6, 7, 8],
    "sleep_adequacy": [1, 2, np.nan, 4, 3, 5, 2, 1],
    "sleep_quality": [2, 3, 3, 4, 3, 5, 2, 2],
    "exercise_frequency": [0, 1, 0, 1, 0, 1, 0, 1],
    "socializing_frequency": [1, 2, 1, 3, 2, 1, 0, 2],
}, index=toy_dates)
toy_builder = FeatureBuilder(lookback=3, horizon=1, sleep_decay=0.5)
toy_x, toy_y, toy_alignment = toy_builder.build(toy)
third = toy_dates[2]
assert np.isclose(toy_x.loc[third, "anxiety_mean_3d"], (1 + 2) / 2)
assert np.isclose(toy_x.loc[third, "anxiety_observed_3d"], 2 / 3)
assert np.isnan(toy_x.loc[third, "anxiety_today"])
assert toy_x.loc[third, "anxiety_missing_today"] == 1
np.testing.assert_allclose(toy_x["sleep_shortfall"].iloc[:4], [2, 2, 1, 0.5])
np.testing.assert_allclose(toy_x["sleep_shortfall_missing_weight"].iloc[:4], [0, 0, 1, 0.5])

# Verify the missing-input bound by trying both endpoints allowed by the codebook.
worst_missing_sleep = sleep_shortfall_features(toy["sleep_adequacy"].fillna(1), 0.5)
best_missing_sleep = sleep_shortfall_features(toy["sleep_adequacy"].fillna(5), 0.5)
np.testing.assert_allclose(best_missing_sleep["sleep_shortfall"], toy_x["sleep_shortfall"])
np.testing.assert_allclose(worst_missing_sleep["sleep_shortfall"] - toy_x["sleep_shortfall"],
                           2 * toy_x["sleep_shortfall_missing_weight"])
unreported = toy.copy()
unreported.loc[:third, "anxiety_level"] = np.nan
unreported_x, _, _ = toy_builder.build(unreported)
assert np.isnan(unreported_x.loc[third, "anxiety_mean_3d"])
assert unreported_x.loc[third, "anxiety_observed_3d"] == 0

assert np.isnan(toy_y.loc[toy_dates[1]])  # its target rating is missing, not filled
assert toy_y.loc[third] == 4
assert toy_alignment.loc[third, "target_date"] == toy_dates[3]
assert toy_x.loc[pd.Timestamp("2024-01-05"), "target_is_weekend"] == 1  # target Saturday
_, three_day_y, three_day_alignment = FeatureBuilder(horizon=3).build(toy)
assert three_day_y.iloc[0] == 4
assert three_day_alignment.iloc[0]["target_date"] == toy_dates[3]
""")

md(r"""
The eight-day example below is small enough to check on paper. After that, I make a copy of the full dataset and change its future measurements. Earlier features should be unaffected; later targets, of course, can change.
""")

code(r"""
for broken_calendar in [toy.drop(toy_dates[2]), toy.iloc[::-1], toy.iloc[[0, 0, 1, 2, 3, 4, 5, 6, 7]]]:
    try:
        FeatureBuilder().build(broken_calendar)
    except ValueError:
        pass
    else:
        raise AssertionError("An invalid daily calendar was accepted")
try:
    FeatureBuilder(horizon=0)
except ValueError:
    pass
else:
    raise AssertionError("The forecasting builder accepted a same-day target")

for cutoff in ["2023-01-03", "2023-07-01", "2025-06-30"]:
    changed = clean.copy()
    future = changed.index > pd.Timestamp(cutoff)
    for column, (low, high) in DataCleaner.VALID_RANGES.items():
        high = 5 if high is None else high  # valid alternate socializing count
        changed.loc[future, column] = np.where(changed.loc[future, column] == low, high, low)
    changed_x, _, _ = builder.build(changed)
    prefix_x, _, _ = builder.build(clean.loc[:cutoff])
    pd.testing.assert_frame_equal(all_features.loc[:cutoff], changed_x.loc[:cutoff])
    pd.testing.assert_frame_equal(all_features.loc[:cutoff], prefix_x)

changed_today = clean.copy()
cutoff = pd.Timestamp("2025-06-30")
old = changed_today.loc[cutoff, "sleep_adequacy"]
changed_today.loc[cutoff, "sleep_adequacy"] = 1 if old != 1 else 5
changed_x, _, _ = builder.build(changed_today)
assert changed_x.loc[cutoff, "sleep_adequacy_today"] != all_features.loc[cutoff, "sleep_adequacy_today"]
pd.testing.assert_frame_equal(all_features.loc[:cutoff].iloc[:-1], changed_x.loc[:cutoff].iloc[:-1])

print("Passed: hand calculations, missing-input handling, horizon alignment, calendar guards,")
print("future-change invariance, prefix reproducibility, and response to an available input.")
""")
interp("feature_checks")

md(r"""
### 6.6 Which rows can become training or evaluation examples?

The builder returns every issue date. I now decide which of those dates has a target I can actually score:

1. Leave out the first $k-1$ issue dates, which do not have a full calendar lookback inside the file. A full calendar window can still contain missing measurements.
2. Leave out forecasts whose target date falls beyond the end of the file.
3. Leave out forecasts with an unrecorded target anxiety rating.

The order matters. I align the target on the full calendar **before** removing rows. Dropping a day first would make a row shift jump across the gap and call it tomorrow.
Missing predictors can remain. I might have no rating for tonight but still have a recorded rating tomorrow, so that forecast is worth keeping. Later fits will impute predictors using their fitting rows only. Persistence will also need a fallback for an absent current rating; I define that with the baselines.
""")

code(r"""
full_window = alignment["full_window"]
target_in_file = alignment["target_in_calendar"]
observed_target = all_targets.notna()
eligible = full_window & target_in_file & observed_target

row_audit = pd.Series({
    "Issue dates in the original calendar": len(clean),
    "After requiring a full calendar lookback": int(full_window.sum()),
    "After requiring target date inside the file": int((full_window & target_in_file).sum()),
    "After requiring an observed target rating": int(eligible.sum()),
}, name="rows")
display(row_audit.to_frame())

X_features = all_features.loc[eligible].copy()
y_next = all_targets.loc[eligible].copy()
forecast_dates = alignment.loc[eligible].copy()

assert X_features.index.equals(y_next.index)
assert X_features.index.equals(forecast_dates.index)
assert y_next.notna().all()
expected_y = clean["anxiety_level"].reindex(pd.DatetimeIndex(forecast_dates["target_date"]))
np.testing.assert_array_equal(y_next.to_numpy(), expected_y.to_numpy())

print(f"Ready for chronological splitting: {len(X_features):,} forecasts × {X_features.shape[1]} candidate features")
print(f"Target dates: {forecast_dates['target_date'].min().date()} to {forecast_dates['target_date'].max().date()}")
print(f"Retained forecasts with at least one missing predictor: {X_features.isna().any(axis=1).sum()}")
print(f"Retained forecasts with missing current anxiety: {X_features['anxiety_today'].isna().sum()}")
print(f"Missing predictor cells: {X_features.isna().sum().sum()}")

modeling_table = X_features.copy()
modeling_table.insert(0, "target_date", forecast_dates["target_date"])
modeling_table["target_anxiety"] = y_next
print("The aligned modeling table and feature dictionary remain available in memory.")
print("No imputation, scaling or model fitting has been applied.")
""")
interp("feature_rows")



md(r"""
### 6.7 Choosing $k$

I start with seven days because I can explain what it contains: today's rating, a short three-day average and a full-week average. The comparison below will test whether a week is a useful choice.
A longer window could smooth noisy ratings or blur a recent change. A shorter one could react faster but rely on less history. Section 11 compares $k=1,3,7,14$ using development results. The table below only checks which columns and rows each choice produces. To compare them fairly, I will use common target dates where possible, since longer windows lose more initial dates. The sleep score has a separate memory setting: changing $k$ does not change its decay. I hold that recurrence fixed in the window experiment. The untested decay and threshold remain assumptions of this feature design.
""")

code(r"""
window_rows = []
for k in [1, 3, 7, 14]:
    candidate = FeatureBuilder(lookback=k, horizon=1, sleep_decay=SLEEP_DECAY)
    candidate_x, candidate_y, candidate_dates = candidate.build(clean)
    usable = candidate_dates["full_window"] & candidate_dates["target_in_calendar"] & candidate_y.notna()
    window_rows.append({"k (calendar days)": k,
                        "anxiety averaging windows": str(candidate.windows),
                        "candidate features": candidate_x.shape[1],
                        "eligible forecasts": int(usable.sum())})
display(pd.DataFrame(window_rows).set_index("k (calendar days)"))
print("Construction counts only. Section 11 will compare validation errors.")
""")

# ---------------------------------------------------------------------------
# 7. Define the first model before fitting it
# ---------------------------------------------------------------------------
md(r"""
<a id="section-7"></a>

## 7. Ridge regression
Each row now pairs what I know tonight with tomorrow evening's anxiety. I start with a prediction rule whose calculation I can follow from the inputs to the answer. Ridge gives each input a weight and adds the contributions. It learns those weights from earlier days, with a penalty that discourages large coefficients. I can then see how the forecast uses recent anxiety and habits, and compare it with a model that only has history. There are three questions here: how do I calculate a prediction, how do I learn its weights, and does that fitted rule work on later dates? I work through the prediction and fitting equations here, then test the fitted rule on later dates.
### 7.1 Why this model comes first
Today's anxiety, its three-day average and its seven-day average share observations. The two sleep ratings and accumulated shortfall can overlap too. With correlated inputs, quite different weights can make similar predictions. One coefficient may become large and positive while another becomes large and negative, with the two mostly canceling. This is **multicollinearity**. It can make individual weights sensitive to which days were used for fitting, even when predictions remain reasonable. Ridge makes those large, canceling weights more expensive. It does not tell me which correlated feature deserves causal credit. The price is shrinkage bias: the fitted relationship moves away from the best unpenalized training fit. The possible benefit is lower variance, meaning less sensitivity to the particular fitting sample. This is the **bias–variance tradeoff**. Too much shrinkage can erase useful relationships, so I choose its strength from development forecasts rather than from how neat the coefficients look. Ridge also makes a clear approximation: each input has one additive slope. A change from sleep adequacy 1 to 2 contributes the same modeled amount as a change from 4 to 5, with the other inputs fixed. These are ordered ratings, so equal steps are an assumption. Later, the forest lets me test thresholds and interactions without specifying each one in advance.
""")

md(r"""
### 7.2 What the symbols mean here

There are **1,365 eligible forecasts and 17 input columns**. That is the whole pool; $n$ will mean the number of rows used by a particular fit, not all 1,365. Section 8 assigns the dates to their partitions. In Section 6, $x_t$ meant the nine core inputs and $\widetilde x_t$ added the supporting columns. From here, $x_t$ means the **complete 17-column input after preprocessing**. None of the supporting columns has disappeared. The target subscript is easy to misread: $y_t$ belongs to the forecast issued at $t$, so $y_t=a_{t+1}$. Today's rating $a_t$ is an input I already have. Tomorrow's rating is the unknown outcome.
""")

code(r"""
n_eligible, d_features = X_features.shape
ridge_notation = pd.DataFrame([
    (r"t", "Forecast issue date", "An evening whose inputs are available"),
    (r"n", "Number of rows used in a particular fit", "Defined by the training dates or CV fold; not the whole pool"),
    (r"d", "Number of input columns", str(d_features)),
    (r"x_t", "One preprocessed feature vector", f"{d_features} values, all available by evening t"),
    (r"X", "Preprocessed training design matrix", f"n rows × {d_features} columns"),
    (r"y_t = a_(t+1)", "Observed target", "Tomorrow evening's 0–10 self-rating"),
    (r"w", "Feature weights", f"{d_features} learned coefficients"),
    (r"b", "Intercept", "One learned constant; excluded from the penalty"),
    (r"y_hat_t", "Model forecast of y_t", "A real-valued anxiety prediction"),
    (r"alpha", "Penalty strength", "Non-negative; selected using development data"),
], columns=["Symbol", "Meaning", "In this notebook"]).set_index("Symbol")
display(ridge_notation)
print(f"Eligible pool: {n_eligible:,} rows; candidate inputs: {d_features}.")
print("No training dates, preprocessing parameters or coefficients have been fitted here.")
""")

md(r"""
### 7.3 From one evening's inputs to a forecast

For one evening, the calculation is

$$\widehat{y}_t=b+x_t^\top w=b+\sum_{j=1}^{d}x_{tj}w_j.$$

For $n$ rows together, it is

$$\widehat{\mathbf y}=Xw+b\mathbf 1_n.$$

Writing out the multiplication shows where the 17 inputs go:

$$\underbrace{\begin{bmatrix}
x_{t_1,1}&\cdots&x_{t_1,17}\\
x_{t_2,1}&\cdots&x_{t_2,17}\\
\vdots&&\vdots\\
x_{t_n,1}&\cdots&x_{t_n,17}
\end{bmatrix}}_{X:\ n\times17}
\underbrace{\begin{bmatrix}w_1\\w_2\\\vdots\\w_{17}\end{bmatrix}}_{w:\ 17\times1}
+\underbrace{b\begin{bmatrix}1\\1\\\vdots\\1\end{bmatrix}}_{n\times1}
=\underbrace{\begin{bmatrix}\widehat y_{t_1}\\\widehat y_{t_2}\\\vdots\\\widehat y_{t_n}\end{bmatrix}}_{\widehat{\mathbf y}:\ n\times1}.$$

One row is one forecast; one column is the same input across forecasts. The retained issue dates $t_i$ need not be consecutive, since missing targets have been excluded after alignment. NumPy's `X @ w + b` multiplies each input by its weight, sums across the row and adds the intercept. The intercept sets the reference level. The weighted inputs move the prediction around it. There is no nonlinear transformation at the end: the output is a numerical anxiety forecast. 

**Preparing the inputs inside each fit.** The columns currently have different units and some missing entries. I first fill missing predictors with their fitting medians, then standardize:

$$x_{tj}=\frac{v_{tj}-\mu_j}{s_j},$$

Here $v_{tj}$ is an observed or imputed value, and $\mu_j,s_j$ come from that fit's imputed training rows. A constant column uses scale 1. Later rows use those stored statistics. The target stays on its original scale. Also, this $s_j$ is a feature standard deviation, not the sleep rating $s_t$. Ridge needs this scaling because the penalty acts on weights. If I multiplied an input by ten and divided its weight by ten, the predictions would stay the same but that weight's squared penalty would fall by a factor of one hundred. Standardization stops a choice of units from deciding the relative penalty strength. It does not remove correlations. I standardize all 17 columns, including the supporting indicators. A constant indicator becomes zero within that fit. The pipeline in Section 9 keeps the imputer and scaler inside the fitting boundary.
For a small example, take two standardized inputs: current anxiety is one standard deviation above its fitting mean, and sleep adequacy is one below. With supplied weights $0.6,-0.2$ and intercept 3:

$$\widehat y=3+(1)(0.6)+(-1)(-0.2)=3.8.$$

| Part of the calculation | Value | Contribution to the forecast |
|---|---:|---:|
| Intercept | $b=3$ | $3.0$ points |
| Current anxiety | $x_1=1,\ w_1=0.6$ | $+0.6$ points |
| Sleep adequacy | $x_2=-1,\ w_2=-0.2$ | $+0.2$ points |
| Total | $3.0+0.6+0.2$ | $3.8$ points |

The sleep contribution is positive because two negative numbers are multiplied. What enters the forecast is $x_jw_j$, not just the sign of $w_j$. These weights are for illustration; they were not learned from the journal. For a fitted standardized input, $w_j$ describes a one-standard-deviation change while the other inputs stay fixed. A binary flag's full 0-to-1 change contributes $w_j/s_j$, since that raw change is not usually one standard deviation. Changing today's anxiety in a real record also changes its rolling summaries, so holding every other input fixed is a conditional reading of the equation. Linear predictions can fall outside 0–10. I score the raw outputs and count those cases. Any clipping rule would need to be chosen on development data before final evaluation.
""")

md(r"""
### 7.4 What does learning the weights mean?

A prediction leaves a residual $y_t-\widehat y_t$. Squaring makes its sign disappear and gives larger misses more influence: an error of 2 contributes four times as much as an error of 1. Averaging gives the data-fit part of the objective; summing squared weights gives the penalty:

$$\mathrm{MSE}(w,b)=\frac1n\sum_{i=1}^{n}\left[y_{t_i}-\left(b+\sum_{j=1}^{d}x_{t_i j}w_j\right)\right]^2,
\qquad \lVert w\rVert_2^2=\sum_{j=1}^{d}w_j^2.$$

Together they give ridge's objective: $$\boxed{J(w,b)=\underbrace{\frac1n\lVert\mathbf y-Xw-b\mathbf 1_n\rVert_2^2}_{\text{mean squared training error}}+\underbrace{\alpha\lVert w\rVert_2^2}_{\text{penalty for large weights}}.}$$

Learning means finding $(\widehat w,\widehat b)=\operatorname*{arg\,min}_{w,b}J(w,b)$. `arg min` returns the parameter values at the minimum, not the minimum loss itself. The model learns $w,b$ during fitting; I choose alpha separately using development forecasts. At $\alpha=0$, this is ordinary least squares. Increasing alpha makes large magnitudes more expensive, whether their signs are positive or negative. Doubling a weight quadruples its contribution to the penalty. Ridge usually shrinks weights without making them exactly zero, and correlated coefficients need not shrink by the same percentage.
A very strong penalty pushes predictions toward the intercept. I leave that intercept unpenalized so the model can learn the overall anxiety level without being pulled toward zero. Differentiating with respect to it shows why: $$\frac{\partial J}{\partial b}=-\frac{2}{n}\sum_{i=1}^{n}(y_{t_i}-x_{t_i}^\top w-b)=0
\quad\Longrightarrow\quad
\widehat b=\overline y-\overline x^\top\widehat w.$$

With centered inputs, $\overline x=0$, so $\widehat b=\overline y$. The weights describe deviations from the fitting target mean. This result applies to the unweighted objective above.
The fit term and penalty are in squared rating units. Later, RMSE takes a square root to return to anxiety points. The full $J$ is a training objective, however; the penalty is not an error on a future day. Held-out MAE, RMSE, $R^2$ and persistence skill will judge the forecasts.
The function below evaluates supplied weights. `X @ w + b` calculates predictions, the mean squared residual calculates fit, and `alpha * (w @ w)` calculates the penalty. I return both parts so I can see why the total changes. Shape and finite-value checks catch an unprocessed or misaligned input before calculating a loss. For the worked example, both columns are $[-1,0,1]^\top$, the targets are $[1,3,5]^\top$, and the intercept is 3. Since the columns are identical, predictions depend only on $w_1+w_2$. Weights $(2,0)$ and $(1,1)$ therefore fit equally well. Alpha is set to 0.25 to make the arithmetic easy to follow; it is not the journal's tuned penalty.
""")

code(r"""
def ridge_loss_components(X, y, w, b, alpha):
    '''Average squared error + alpha * squared weights; intercept unpenalized.'''
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or w.shape != (X.shape[1],):
        raise ValueError("Expected X: (n, d), y: (n,), and w: (d,)")
    if len(y) == 0 or not all(np.isfinite(a).all() for a in (X, y, w)):
        raise ValueError("The loss needs nonempty, finite, preprocessed inputs")
    if not np.isscalar(b) or not np.isscalar(alpha):
        raise ValueError("b and alpha must be scalars")
    if not np.isfinite(b) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("b must be finite, and alpha must be finite and non-negative")
    predictions = X @ w + b
    mse = float(np.mean((y - predictions) ** 2))
    penalty = float(alpha * (w @ w))
    return {"MSE": mse, "Penalty": penalty, "Objective": mse + penalty}


# Deliberately artificial inputs: two identical columns make overlap exact.
# These are arithmetic examples, not observations or fitted journal models.
demo_X = np.array([[-1., -1.], [0., 0.], [1., 1.]])
demo_y = np.array([1., 3., 5.])
demo_b, demo_alpha = 3., 0.25
demo_weights = {
    "A · all weight on one input": np.array([2., 0.]),
    "B · share the same contribution": np.array([1., 1.]),
    "C · smaller total contribution": np.array([0.5, 0.5]),
}
demo_losses = pd.DataFrame({
    name: {"w1": weights[0], "w2": weights[1],
           **ridge_loss_components(demo_X, demo_y, weights, demo_b, demo_alpha)}
    for name, weights in demo_weights.items()
}).T
display(demo_losses.round(3))

# Both exact-fit choices predict the same values; B has half A's penalty.
np.testing.assert_allclose(demo_X @ demo_weights[list(demo_weights)[0]] + demo_b, demo_y)
np.testing.assert_allclose(demo_X @ demo_weights[list(demo_weights)[1]] + demo_b, demo_y)
np.testing.assert_allclose(demo_losses["MSE"], [0., 0., 2 / 3])
np.testing.assert_allclose(demo_losses["Penalty"], [1., 0.5, 0.125])

# Shifting every target and the intercept together must not change the loss.
shifted = ridge_loss_components(demo_X, demo_y + 2, np.array([1., 1.]), demo_b + 2, demo_alpha)
np.testing.assert_allclose(shifted["Objective"], demo_losses.iloc[1]["Objective"])
print("Hand calculations and the unpenalized-intercept check passed.")
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 6))
positions = np.arange(len(demo_losses))
ax.bar(positions, demo_losses["MSE"], color=BLUE, width=0.5, label="Mean squared error")
ax.bar(positions, demo_losses["Penalty"], bottom=demo_losses["MSE"],
       color=ORANGE, width=0.5, label="Weight penalty")
for pos, total in zip(positions, demo_losses["Objective"]):
    ax.text(pos, total + 0.025, f"J = {total:.3f}", ha="center", va="bottom", color=INK, fontsize=11)
ax.set_xticks(positions, ["A\nweights (2, 0)", "B\nweights (1, 1)", "C\nweights (0.5, 0.5)"])
ax.tick_params(axis="x", length=0, pad=10)
ax.set_ylim(0, 1.15)
ax.set_xlim(-0.6, 2.6)
ax.set_ylabel("Training objective, J")
ax.set_title("The same fit can come with a smaller penalty", pad=32)
ax.text(0, 1.025, "Artificial three-row example · intercept = 3 · alpha = 0.25 · supplied weights",
        transform=ax.transAxes, fontsize=10, color=INK_2)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
fig.tight_layout()
plt.show()
""")
interp("ridge_setup_demo")

md(r"""
### 7.5 One convention to keep consistent

I divide squared error by $n$. Scikit-learn's `Ridge` uses a sum:

$$\lVert\mathbf y-Xw-b\mathbf 1_n\rVert_2^2+\alpha_{\mathrm{sklearn}}\lVert w\rVert_2^2.$$

Multiplying my objective by $n$ leaves its minimizer unchanged, so the equivalent library setting is

$$\alpha_{\mathrm{sklearn}}=n\alpha.$$

The multiplication gives

$$nJ(w,b)=\lVert\mathbf y-Xw-b\mathbf 1_n\rVert_2^2+n\alpha\lVert w\rVert_2^2.$$

For example, my alpha of 0.01 in a 100-row fit corresponds to sklearn alpha 1. When the fitting sample changes, that conversion changes too. Using the same numeric alpha in both implementations would solve different problems. The rows, preprocessing and intercept treatment must match as well. This is the convention in the [Ridge documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html). I use it for each fold later.

### 7.6 A preview of the Bayesian interpretation

The same penalty follows from a probability model. Suppose the targets have independent Gaussian errors around the linear prediction, $\mathbf y\mid X,w,b\sim\mathcal N(Xw+b\mathbf1_n,\sigma^2I)$, and the slopes have prior $w\sim\mathcal N(0,\tau^2I)$. A flat prior on $b$ leaves the intercept unpenalized. The residual variance $\sigma^2$ describes variation around the predicted level. The prior variance $\tau^2$ controls how widely I allow the slopes to vary before seeing the targets. A zero-centered slope prior does not say that anxiety should average zero: the intercept still learns the level.

Bayes' rule combines likelihood and prior:

$$p(w,b\mid X,\mathbf y)\ \propto\ \underbrace{p(\mathbf y\mid X,w,b)}_{\text{likelihood: agreement with observations}}\ \underbrace{p(w)}_{\text{prior: preference over weights}}.$$
Taking a negative logarithm turns the two Gaussian exponential terms into a sum of quadratic costs:
$$\frac{\lVert\mathbf y-Xw-b\mathbf 1_n\rVert_2^2}{2\sigma^2}+\frac{\lVert w\rVert_2^2}{2\tau^2}.$$
Multiplying by $2\sigma^2/n$ recovers our objective when
$$\alpha=\frac{\sigma^2}{n\tau^2},\qquad \alpha_{\mathrm{sklearn}}=\frac{\sigma^2}{\tau^2}.$$
At fixed $n$ and noise variance, a smaller prior variance gives a stronger penalty. At fixed prior variance, larger residual noise gives the data less influence relative to the prior. These are relationships between assumed variances, not estimates of them yet.
Ridge is therefore the **maximum a posteriori (MAP)** estimate under this model: it chooses the point where posterior density is largest. A point estimate does not itself provide coefficient intervals. Section 15 calculates the conditional posterior and compares its intervals with a block bootstrap.
The Gaussian interpretation needs stronger assumptions than the prediction rule alone. Ratings are bounded, and errors may remain dependent after including history. The independence assumption concerns those remaining errors; adding yesterday's rating does not automatically make it true.


The next step is to set the evaluation dates and baseline forecasts. I then tune the penalty and compare the full model with a history-only version to see whether habits add useful information.
""")

# ---------------------------------------------------------------------------
# 8. Chronological evaluation, baselines and split comparison
# ---------------------------------------------------------------------------
  # Preserve the blank code cell added directly in the notebook.

md(r"""
<a id="section-8"></a>

## 8. Split, baselines, and the leakage demonstration

Before fitting ridge, I need a fair forecasting setup and a simple rule to compare it with. Tomorrow must be predicted from information available tonight, so the main evaluation follows calendar order. Here I fix the dates and baseline rules, then compare shuffled and chronological validation within training.

### 8.1 Split by the date I am predicting

A forecast has an issue evening and a target evening. I assign it to a partition by its **target date**:

| Partition | Target-date rule | Purpose |
|---|---|---|
| Training | Through 30 June 2025 | Learn preprocessing and coefficients; run internal time-series CV |
| Validation | 1 July–31 December 2025 | Compare development choices and check baseline performance |
| Final evaluation | 1 January 2026 onward | Compare the frozen choices in Section 14 |

The forecast issued on **30 June 2025** targets **1 July**, so it belongs to validation. The last training target is the rating for 30 June, already available that evening. That is the boundary our question allows. The dates stay fixed. The counts below reflect eligible forecasts after alignment and missing-target exclusions, rather than every calendar day in each period. I have already plotted 2026 in Section 5. I keep it out of fitting and tuning, but that earlier exploration means it is not completely unseen data. I return to this limitation when discussing the final results.
""")

code(r"""
target_dates = forecast_dates["target_date"]
TRAIN_END = pd.Timestamp("2025-06-30")
VALIDATION_END = pd.Timestamp("2025-12-31")
split_masks = {
    "Training": target_dates <= TRAIN_END,
    "Validation": (target_dates > TRAIN_END) & (target_dates <= VALIDATION_END),
    "Final evaluation": target_dates > VALIDATION_END,
}
membership = pd.DataFrame(split_masks).astype(int)
assert membership.sum(axis=1).eq(1).all()
assert X_features.index.is_monotonic_increasing and X_features.index.is_unique

split_manifest = pd.DataFrame([
    {"Partition": name, "Forecasts": int(mask.sum()),
     "First issue": X_features.index[mask].min().date(),
     "Last issue": X_features.index[mask].max().date(),
     "First target": target_dates.loc[mask].min().date(),
     "Last target": target_dates.loc[mask].max().date()}
    for name, mask in split_masks.items()
]).set_index("Partition")
display(split_manifest)

X_train = X_features.loc[split_masks["Training"]].copy()
y_train = y_next.loc[X_train.index].copy()
X_val = X_features.loc[split_masks["Validation"]].copy()
y_val = y_next.loc[X_val.index].copy()
final_issue_dates = X_features.index[split_masks["Final evaluation"]]

# A label used for fitting must already be observed at the first held-out issue time.
assert target_dates.loc[X_train.index].max() <= X_val.index.min()
assert target_dates.loc[X_val.index].max() <= final_issue_dates.min()
assert X_train.index.intersection(X_val.index).empty
assert X_train.index.intersection(final_issue_dates).empty
assert X_val.index.intersection(final_issue_dates).empty
assert target_dates.loc[pd.Timestamp("2025-06-30")] == pd.Timestamp("2025-07-01")
assert split_masks["Validation"].loc[pd.Timestamp("2025-06-30")]
assert len(X_train) + len(X_val) + len(final_issue_dates) == len(X_features)
print(f"Training design: n = {len(X_train):,}, d = {X_train.shape[1]} before preprocessing.")
print("Final-evaluation rows are identified; no 2026 predictions or scores are computed here.")
""")

code(r"""
import matplotlib.dates as mdates

fig, ax = plt.subplots(figsize=(12, 3.4))
for name, color in [("Training", BLUE), ("Validation", ORANGE), ("Final evaluation", "#d8d8d2")]:
    row = split_manifest.loc[name]
    left = mdates.date2num(pd.Timestamp(row["First target"]))
    right = mdates.date2num(pd.Timestamp(row["Last target"]) + pd.Timedelta(days=1))
    ax.barh(0, right - left, left=left, height=0.65, color=color, edgecolor=SURFACE, linewidth=2)
    label = f"{name}\n{row['Forecasts']:,} forecasts"
    ax.text((left + right) / 2, 0, label, ha="center", va="center",
            color="white" if name != "Final evaluation" else INK, fontsize=10, weight="bold")
ax.xaxis_date()
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.set_yticks([])
ax.set_ylim(-0.55, 0.55)
ax.set_title("A forecast belongs to the period containing its target date", pad=20)
ax.set_xlabel("Target date · band widths show calendar time; labels count eligible forecasts")
ax.grid(axis="y", visible=False)
ax.spines["left"].set_visible(False)
fig.tight_layout()
plt.show()
""")
interp("split_results")

md(r"""
### 8.2 What happens during a held-out period?

These are **successive one-day-ahead forecasts**. After I record day $t$, I use the information available then to predict $a_{t+1}$. Once tomorrow's rating is observed, it can become history for the next forecast. I am not standing on 30 June and predicting six months without observing anything else. The mean baseline stays fixed within a held-out block, while persistence and rolling means update their inputs as the days arrive. Ridge will also receive new inputs, but its imputer, scaler and coefficients stay fixed within that block. Expanding CV refits at the start of each fold.
For a one-day horizon, I do not need an extra gap under this evening-after-observation timing: the last fitting target may be known on the first scored issue evening, but never after it. The code checks that boundary. Overlapping past-history windows are expected in successive forecasts. For the longer horizon in Section 11, I check actual label dates and remove fitting rows whose outcomes would arrive too late.
""")

md(r"""
### 8.3 Three simple forecasts I need to beat

Before giving a model credit, I want to know whether it improves on an easy forecast I could make myself:

| Baseline | Forecast issued at evening $t$ | What it tests |
|---|---|---|
| Training mean | $\widehat a_{t+1}=\overline a_{\mathrm{train\ targets}}$ | Is knowing the overall training level enough? |
| Persistence | $\widehat a_{t+1}=a_t$ | How far does “tomorrow will be like today” take me? |
| Seven-day mean | $\widehat a_{t+1}=\operatorname{mean}\{a_u:\ t-6\leq u\leq t,\ a_u\text{ observed}\}$ | Does smoothing the last week help? |

The seven-day rule averages recorded ratings within the actual calendar window. It does not join days across a missing gap. All three baselines are scored on the same dates as the models. I also need a rule for missing history. If tonight's rating is absent, persistence uses the most recent recorded rating on or before tonight. If the whole seven-day window is absent, the rolling mean uses that persistence forecast. If no past rating exists at all, both use the fitting targets' mean. In the scored CV blocks, those fitting targets are already available. That forward fill defines a prediction; it does not fill the journal or its outcomes. Each fold calculates its own fitting mean and fallback. A missing current input does not let a baseline skip a difficult target.
""")

code(r"""
def baseline_predictions(fit_y, issue_features, daily_anxiety):
    '''Forecast the supplied issue dates, using only history through each date.'''
    if fit_y.empty or fit_y.isna().any():
        raise ValueError("Baseline fitting targets must be nonempty and observed")
    training_mean = float(fit_y.mean())
    last_observed = daily_anxiety.ffill().reindex(issue_features.index)
    persistence = issue_features["anxiety_today"].fillna(last_observed).fillna(training_mean)
    week_mean = issue_features["anxiety_mean_7d"].fillna(persistence)
    result = pd.DataFrame({"Training mean": training_mean,
                           "Persistence": persistence,
                           "Seven-day mean": week_mean}, index=issue_features.index)
    assert result.index.equals(issue_features.index)
    assert np.isfinite(result.to_numpy()).all()
    return result


validation_baselines = baseline_predictions(y_train, X_val, clean["anxiety_level"])
validation_history_audit = pd.Series({
    "Scored validation forecasts": len(X_val),
    "Missing current rating: persistence uses earlier history": int(X_val["anxiety_today"].isna().sum()),
    "Entire seven-day history missing: rolling mean uses fallback": int(X_val["anxiety_mean_7d"].isna().sum()),
}, name="forecasts")
display(validation_history_audit.to_frame())

# Check an actual missing-current-rating row against its available history.
missing_current_dates = X_features.index[X_features["anxiety_today"].isna()]
for issue in missing_current_dates:
    if issue >= X_val.index.min():
        continue  # this check uses earlier training-period examples, not final-period predictions
    expected = clean.loc[:issue, "anxiety_level"].dropna().iloc[-1]
    available_fit_y = y_train.loc[target_dates.loc[y_train.index] <= issue]
    actual = baseline_predictions(available_fit_y, X_features.loc[[issue]], clean["anxiety_level"])
    assert np.isclose(actual.loc[issue, "Persistence"], expected)

# At several issue times, removing later observations must leave forecasts unchanged.
for cutoff in [X_val.index[0], X_val.index[len(X_val) // 2], X_val.index[-1]]:
    prefix_predictions = baseline_predictions(y_train, X_val.loc[:cutoff], clean.loc[:cutoff, "anxiety_level"])
    pd.testing.assert_frame_equal(validation_baselines.loc[:cutoff], prefix_predictions)
assert np.allclose(validation_baselines["Seven-day mean"],
                   X_val["anxiety_mean_7d"].fillna(validation_baselines["Persistence"]))
print("Baseline alignment, missing-current fallback and future-prefix checks passed.")
""")

md(r"""
### 8.4 How I will score a forecast

For $m$ scored forecasts, take residual $e_i=y_i-\widehat y_i$:

$$\mathrm{MAE}=\frac1m\sum_i|e_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac1m\sum_i e_i^2},\qquad
R^2=1-\frac{\sum_i e_i^2}{\sum_i(y_i-\overline y_{\mathrm{eval}})^2}.$$

MAE is the average size of a miss in anxiety points. RMSE is in the same units but puts more weight on large misses. Lower is better for both.

$R^2$ compares squared errors with the evaluated targets' own mean. It can be negative. That mean is calculated from outcomes after they arrive; it is a mathematical reference, unlike the training-mean baseline that can actually be issued in advance. If the targets are all identical, I report $R^2$ as undefined.

I also calculate MAE skill against persistence:

$$\mathrm{Skill}_{\mathrm{pers}}=1-\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{persistence}}}.$$

Skill 0.10 means 10% lower MAE on those same dates. Zero is a tie; a negative value means worse. The ratio is undefined if persistence has zero error. The persistence rule includes its missing-history fallback. The code calculates these sums directly with NumPy and checks example results against sklearn. `ModelEvaluator` in Section 9 uses the same definitions.
""")

code(r"""
# Regression metrics implemented directly from their definitions.
def _metric_arrays(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected aligned, nonempty one-dimensional arrays")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metric inputs must be finite")
    return actual, predicted

def mean_absolute_error(actual, predicted):
    actual, predicted = _metric_arrays(actual, predicted)
    return float(np.mean(np.abs(actual-predicted)))

def root_mean_squared_error(actual, predicted):
    actual, predicted = _metric_arrays(actual, predicted)
    return float(np.sqrt(np.mean((actual-predicted)**2)))

def r2_score(actual, predicted):
    actual, predicted = _metric_arrays(actual, predicted)
    sse = float(np.sum((actual-predicted)**2))
    total = float(np.sum((actual-actual.mean())**2))
    if len(actual) < 2:
        return np.nan
    if total == 0:
        return 1. if sse == 0 else 0.  # sklearn's default force_finite convention
    return 1-sse/total

from sklearn import metrics as sklearn_metrics
for actual, predicted in [([1,3],[2,2]), ([0,2,7],[1,3,4])]:
    for metric in [mean_absolute_error, root_mean_squared_error, r2_score]:
        np.testing.assert_allclose(metric(actual,predicted),getattr(sklearn_metrics,metric.__name__)(actual,predicted))


def regression_scores(actual, predicted, persistence_prediction):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    reference = np.asarray(persistence_prediction, dtype=float)
    if actual.ndim != 1 or not (actual.shape == predicted.shape == reference.shape) or not len(actual):
        raise ValueError("Scores require aligned, nonempty one-dimensional arrays")
    if not all(np.isfinite(a).all() for a in (actual, predicted, reference)):
        raise ValueError("Scores require finite observations and predictions")
    mae = mean_absolute_error(actual, predicted)
    persistence_mae = mean_absolute_error(actual, reference)
    return {"MAE": mae, "RMSE": root_mean_squared_error(actual, predicted),
            "R2": r2_score(actual, predicted) if np.ptp(actual) > 0 else np.nan,
            "Skill vs persistence": 1 - mae / persistence_mae if persistence_mae > 0 else np.nan}


# A hand-calculated score check: MAE = RMSE = 1, R2 = 0, and skill = 0.5.
score_check = regression_scores([1, 3], [2, 2], [0, 0])
np.testing.assert_allclose(list(score_check.values()), [1., 1., 0., 0.5])
assert np.isnan(regression_scores([2, 2], [2, 2], [2, 2])["Skill vs persistence"])
assert np.isnan(regression_scores([2, 2], [2, 2], [1, 1])["R2"])

validation_baseline_scores = pd.DataFrame({
    name: regression_scores(y_val, prediction, validation_baselines["Persistence"])
    for name, prediction in validation_baselines.items()
}).T
display(validation_baseline_scores.round(4))
assert validation_baseline_scores.loc["Persistence", "Skill vs persistence"] == 0
""")
interp("validation_baselines")

md(r"""
### 8.5 What changes when I shuffle time?

I use the training partition to measure how much the score changes when I shuffle the dates. Both procedures use five folds, the same 17 inputs and a fresh median-imputation → standardization → ridge pipeline for every fit. I fix $\alpha=0.01$ in the mean-error convention and convert it to $n_{\mathrm{fold}}\alpha$ for sklearn. This is a diagnostic setting; Section 9 does the tuning. The code constructs the indices directly and checks them against sklearn. For $n$ rows and $F$ expanding folds, each validation block has $q=\lfloor n/(F+1)\rfloor$ rows. The fitting endpoints are $n-Fq,n-(F-1)q,\ldots,n-q$. Shuffled K-fold permutes the indices once and divides them into nearly equal blocks. Shuffling lets a fit use dates later than a forecast it is being asked to score. The held-out target rating can appear as current anxiety in a later training row. It is not placed directly in that held-out prediction's input, but it has entered fitting from the future. Expanding folds keep fitting labels on the available side of the first issue evening. I check dates, not just sorted row indices. Missing targets leave calendar gaps, so equal-size scored blocks need not span equal durations; the audit prints their dates and spans.
The two methods still use different fitting sizes and compositions. Matching the scored dates and alpha convention makes the comparison clearer, but it will not isolate autocorrelation as the only source of a score difference.
""")

code(r"""
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, TimeSeriesSplit


def expanding_window_splits(n_rows, n_splits=5):
    if n_splits < 2 or n_rows < n_splits+1:
        raise ValueError("Need at least two folds and enough rows")
    block = n_rows//(n_splits+1)
    first = n_rows-n_splits*block
    return [(np.arange(end), np.arange(end,end+block))
            for end in range(first,n_rows,block)]

def shuffled_kfold_splits(n_rows, n_splits=5, seed=156):
    if not 2 <= n_splits <= n_rows:
        raise ValueError("Need between two and n_rows folds")
    order = np.random.RandomState(seed).permutation(n_rows)
    folds = []
    for block in np.array_split(order,n_splits):
        validation = np.zeros(n_rows,dtype=bool)
        validation[block] = True
        folds.append((np.flatnonzero(~validation),np.flatnonzero(validation)))
    return folds

DIAGNOSTIC_ALPHA = 0.01  # fixed, mean-squared-error convention; not tuned
cv_splits = {
    "Shuffled KFold": shuffled_kfold_splits(len(X_train)),
    "Expanding TimeSeriesSplit": expanding_window_splits(len(X_train)),
}
for custom, reference in [(cv_splits["Shuffled KFold"], KFold(n_splits=5,shuffle=True,random_state=156).split(X_train)),
                          (cv_splits["Expanding TimeSeriesSplit"], TimeSeriesSplit(n_splits=5).split(X_train))]:
    for (fit, score), (ref_fit, ref_score) in zip(custom,reference):
        np.testing.assert_array_equal(fit,ref_fit)
        np.testing.assert_array_equal(score,ref_score)
cv_predictions = pd.DataFrame(index=X_train.index, columns=list(cv_splits), dtype=float)
cv_future_label_use = pd.DataFrame(False, index=X_train.index, columns=list(cv_splits))
cv_target_in_training_input = pd.DataFrame(False, index=X_train.index, columns=list(cv_splits))
temporal_baseline_oof = pd.DataFrame(index=X_train.index, columns=list(validation_baselines), dtype=float)
fold_records = []

for scheme, folds in cv_splits.items():
    for fold_number, (fit_positions, score_positions) in enumerate(folds, start=1):
        fit_x, score_x = X_train.iloc[fit_positions], X_train.iloc[score_positions]
        fit_y = y_train.iloc[fit_positions]
        fit_target_dates = target_dates.loc[fit_x.index]
        score_target_dates = target_dates.loc[score_x.index]
        latest_fit_label = fit_target_dates.max()

        if scheme == "Expanding TimeSeriesSplit":
            assert latest_fit_label <= score_x.index.min(), "A training label is not available yet"
            temporal_baseline_oof.loc[score_x.index] = baseline_predictions(
                fit_y, score_x, clean["anxiety_level"])

        diagnostic_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=len(fit_x) * DIAGNOSTIC_ALPHA, solver="svd")),
        ])
        diagnostic_model.fit(fit_x, fit_y)
        cv_predictions.loc[score_x.index, scheme] = diagnostic_model.predict(score_x)
        cv_future_label_use.loc[score_x.index, scheme] = score_x.index < latest_fit_label
        cv_target_in_training_input.loc[score_x.index, scheme] = score_target_dates.isin(fit_x.index)
        fold_records.append({
            "Scheme": scheme, "Fold": fold_number, "Fit rows": len(fit_x), "Scored rows": len(score_x),
            "Last fit target": latest_fit_label.date(),
            "First scored target": score_target_dates.min().date(),
            "Last scored target": score_target_dates.max().date(),
            "Scored span (calendar days)": (score_target_dates.max() - score_target_dates.min()).days + 1,
        })

cv_fold_audit = pd.DataFrame(fold_records)
display(cv_fold_audit.loc[cv_fold_audit["Scheme"] == "Expanding TimeSeriesSplit"]
        .drop(columns="Scheme").set_index("Fold"))
assert not cv_future_label_use["Expanding TimeSeriesSplit"].any()
assert not cv_target_in_training_input["Expanding TimeSeriesSplit"].any()
assert cv_predictions["Shuffled KFold"].notna().all()
assert cv_predictions["Expanding TimeSeriesSplit"].notna().sum() == 5 * (len(X_train) // 6)
print("Ten independent pipelines fitted, all within the training period.")
""")

code(r"""
from matplotlib.patches import Patch

# Calendar cells retain their true width, including days with excluded targets.
plot_targets = pd.DatetimeIndex(target_dates.loc[X_train.index])
plot_calendar = pd.date_range(plot_targets.min(), plot_targets.max(), freq="D")
calendar_positions = plot_calendar.get_indexer(plot_targets)
date_edges = mdates.date2num(plot_calendar.append(
    pd.DatetimeIndex([plot_calendar[-1] + pd.Timedelta(days=1)])))
excluded_dates = plot_calendar.difference(plot_targets)
assert clean["anxiety_level"].reindex(excluded_dates).isna().all()
assert len(plot_calendar) == len(X_train) + len(excluded_dates)

# Merge only adjacent calendar cells with identical assignments. This removes
# drawing seams without aggregating dates or changing any fold membership.
def calendar_runs(states, selected_state):
    boundaries = np.r_[0, np.flatnonzero(np.diff(states) != 0) + 1, len(states)]
    return [(date_edges[start], date_edges[end] - date_edges[start])
            for start, end in zip(boundaries[:-1], boundaries[1:])
            if states[start] == selected_state]

not_used_color = "#e6e6e2"
fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.8), dpi=150, sharex=True)
panel_titles = [
    "Shuffled K-fold: training includes earlier and later dates",
    "Expanding-window CV: train on the past, validate on the next period",
]
for ax, (scheme, folds), title in zip(axes, cv_splits.items(), panel_titles):
    row_labels = []
    for fold, (fit_positions, score_positions) in enumerate(folds, start=1):
        # 0 = eligible but unused; 1 = training; 2 = validation; 3 = excluded target.
        states = np.zeros(len(plot_calendar), dtype=int)
        states[plot_calendar.get_indexer(excluded_dates)] = 3
        states[calendar_positions[fit_positions]] = 1
        states[calendar_positions[score_positions]] = 2
        assert np.count_nonzero(states == 1) == len(fit_positions)
        assert np.count_nonzero(states == 2) == len(score_positions)
        assert np.count_nonzero(states == 3) == len(excluded_dates)
        for state, color in [(0, not_used_color), (1, BLUE), (2, ORANGE)]:
            ax.broken_barh(calendar_runs(states, state), (fold - 0.29, 0.58),
                           facecolors=color, edgecolors="none", linewidths=0,
                           antialiased=False)
        # Genuine gaps remain visible; they are not painted as training or unused.
        ax.broken_barh(calendar_runs(states, 3), (fold - 0.29, 0.58),
                       facecolors="white", edgecolors="#595959", linewidths=0.35,
                       hatch="////", antialiased=False)
        row_labels.append(f"Fold {fold}\nTraining {len(fit_positions):,} · Validation {len(score_positions):,}")
    ax.set_yticks(range(1, 6), row_labels)
    ax.set_ylim(5.55, 0.45)  # Fold 1 at the top
    ax.set_xlim(date_edges[0], date_edges[-1])
    ax.set_title(title, fontsize=12, pad=12)
    ax.tick_params(axis="y", labelsize=9.5, length=0, pad=10)
    ax.tick_params(axis="x", labelsize=10, length=3)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[-1].xaxis_date()
half_year_ticks = pd.date_range(plot_calendar[0].normalize().replace(day=1),
                               plot_calendar[-1], freq="MS")
half_year_ticks = half_year_ticks[(half_year_ticks.month.isin([1, 7]))
                                 & (half_year_ticks > plot_calendar[0])]
date_ticks = pd.DatetimeIndex([plot_calendar[0], *half_year_ticks, plot_calendar[-1]])
axes[-1].set_xticks(mdates.date2num(date_ticks), date_ticks.strftime("%b %Y"))
axes[-1].set_xlabel("Target date", fontsize=11, labelpad=8)
fig.legend(handles=[Patch(facecolor=BLUE, label="Training"),
                    Patch(facecolor=ORANGE, label="Validation"),
                    Patch(facecolor=not_used_color, label="Not used in this fold"),
                    Patch(facecolor="white", edgecolor="#595959", hatch="////", label="Excluded target date")],
           loc="lower center", bbox_to_anchor=(0.58, 0.075), ncol=4, fontsize=9.5)
excluded_label = "; ".join(day.strftime("%d %b %Y") for day in excluded_dates)
fig.text(0.02, 0.045,
         f"Hatched gaps: {len(excluded_dates)} missing target ratings — {excluded_label}.",
         fontsize=9.5, color=INK_2)
fig.text(0.02, 0.018,
         "Gray denotes eligible dates unused by that fold. All daily assignments are preserved; no targets are filled.",
         fontsize=9.5, color=INK_2)
fig.subplots_adjust(left=0.21, right=0.985, top=0.94, bottom=0.23, hspace=0.35)
plt.show()
""")

md(r"""
The CV diagram uses the **899 training-partition forecasts** only, from target 8 January 2023 to 30 June 2025. Orange marks a held-out block **inside a fold**, separate from the 184-row July–December validation partition. Gray marks eligible dates that this fold does not use. Counts come from the actual fitting and scoring indices. The six hatched gaps are missing target ratings and are excluded from every fold. They are not missing predictors: those rows can remain and be imputed during fitting. Widths show calendar time, which explains why equal scored counts can cover slightly different spans. The shuffled panel interleaves earlier and later dates. The expanding panel fits on the past and scores the following block. This picture explains the timing; the next table measures accuracy.

### 8.6 Compare scores on the same forecast dates

Shuffled CV scores every training row once. Expanding CV needs an initial fitting period, so the earliest rows have no scored prediction. I keep only dates scored by **both** methods, giving a matched comparison instead of mixing periods. I pool errors across those forecasts. The temporal baselines use the same dates and each fold's fitting mean. Variation between folds is descriptive; the folds are not independent samples from which I can read off a confidence interval.
Two timing checks accompany the scores: did fitting use any label observed after issue time, and did the held-out target occur as a later training row's current-anxiety input? They show why a shuffled protocol can be unsuitable even when its numerical advantage is small.
""")

code(r"""
common_cv_dates = cv_predictions.index[cv_predictions.notna().all(axis=1)]
common_y = y_train.loc[common_cv_dates]
common_persistence = temporal_baseline_oof.loc[common_cv_dates, "Persistence"]
assert temporal_baseline_oof.loc[common_cv_dates].notna().all().all()

c3_scorecard = pd.DataFrame({
    scheme: regression_scores(common_y, cv_predictions.loc[common_cv_dates, scheme], common_persistence)
    for scheme in cv_splits
}).T
print("Chronological vs shuffled ridge scores on common dates (same temporal persistence reference for skill)")
display(c3_scorecard.round(4))

timing_diagnostics = pd.DataFrame({
    "Fit used a label from after issue time (%)": cv_future_label_use.loc[common_cv_dates].mean() * 100,
    "Held-out target occurs in later training inputs (%)": cv_target_in_training_input.loc[common_cv_dates].mean() * 100,
})
print("Timing diagnostics on those same dates")
display(timing_diagnostics.round(1))

training_cv_scores = pd.DataFrame({
    name: regression_scores(common_y, temporal_baseline_oof.loc[common_cv_dates, name], common_persistence)
    for name in temporal_baseline_oof
}).T
training_cv_scores.loc["Ridge (fixed diagnostic alpha)"] = c3_scorecard.loc["Expanding TimeSeriesSplit"]
print("Training-only expanding CV: baselines and fixed-alpha ridge")
display(training_cv_scores.round(4))
print(f"Common evaluation: {len(common_cv_dates):,} forecasts, target dates "
      f"{target_dates.loc[common_cv_dates].min().date()} to {target_dates.loc[common_cv_dates].max().date()}.")
mae_difference = c3_scorecard.loc["Expanding TimeSeriesSplit", "MAE"] - c3_scorecard.loc["Shuffled KFold", "MAE"]
print(f"Temporal MAE minus shuffled MAE: {mae_difference:+.4f} anxiety points.")
print("Positive means shuffled CV looks better; negative means temporal CV looks better.")
""")
interp("c3_results")

md(r"""
### 8.7 Evaluation rules for the remaining experiments

The dates and baseline fallbacks are fixed. Every fit learns preprocessing and model parameters from its fitting rows, and held-out observations enter history only after they become available. I will use expanding CV for development choices and retain persistence in matched scorecards. The shuffled result is a timing diagnostic. Section 9 tunes ridge and evaluates the later 2025 block; Section 14 handles the final comparison, with the earlier exploration of 2026 disclosed.
""")

# ---------------------------------------------------------------------------
# 9. Tune and evaluate the sklearn ridge model
# ---------------------------------------------------------------------------
md(r"""
<a id="section-9"></a>

## 9. Ridge with scikit-learn: tuning and evaluation

Persistence gives the benchmark. I now choose ridge's penalty from the training period, refit on its 899 examples, and forecast July–December 2025. The 2026 rows stay outside this work. The weights and intercept are **parameters** learned during a fit. Alpha is a **hyperparameter** chosen by comparing forecasts from several fits. The later validation block then checks the selected procedure on another period:

| Stage in this section | Rows used | What I am allowed to learn |
|---|---|---|
| Fit one CV pipeline | Earlier part of the 899-row training partition | Medians, scales, weights and intercept for that fold |
| Score that CV pipeline | Its next 149 eligible forecasts | Forecast errors used to compare alpha values |
| Refit after choosing alpha | All 899 training forecasts | One final training-fitted pipeline for this comparison |
| Check the chosen fit | 184 July–December 2025 forecasts | Development performance and error patterns |

The 745 CV forecasts are part of the training partition. Its first 154 examples form the initial fitting period and receive no expanding-CV forecast. I leave those predictions absent; substituting fitted values would mix training error with held-out error.

### 9.1 Preprocessing belongs inside every fit

The pipeline is **median imputation → standardization → ridge**. A fold learns all three steps from its earlier fitting rows. Scored rows are transformed with those stored values and passed to `predict`. Our objective is $J=\mathrm{MSE}+\alpha\lVert w\rVert^2$, so the factory uses `Ridge(alpha=n_fit * alpha)`. Each fold uses its own fitting count for that conversion.
`keep_empty_features=True` keeps a column present if every fitting value is missing. Its fill value is then zero before scaling, matching the stated fallback. The supporting missingness columns remain in the input; zero is not a recovered measurement.

#### What the pipeline actually learns

For feature $j$ in fold $f$, let $m_{fj}$ be the median of observed fitting values. After filling, the scaler calculates $\mu_{fj}$ and $s_{fj}$ from those rows, using divisor $n_f$ (`ddof=0`). The transformation is $$z_{ij}^{(f)}=\frac{\operatorname{impute}(v_{ij};m_{fj})-\mu_{fj}}{s_{fj}}.$$

A constant column uses scale 1. A future value may be far from the fitting mean; I do not recenter the held-out period. Targets remain observed ratings in anxiety points. For example, filling a missing sleep-quality entry uses the median learned from earlier rows. Fitting a scaler once on all 899 rows before CV would let an early fold see the later input distribution. The pipeline prevents that. The causal feature builder prevents a different mistake: putting future measurements into the inputs in the first place.

#### How the tuning calculation works

Let $F_f$ and $V_f$ be fold $f$'s fitting and scoring indices. For each candidate alpha it solves

$$\big(\widehat w_f(\alpha),\widehat b_f(\alpha)\big)
=\operatorname*{arg\,min}_{w,b}\left\{
\frac1{|F_f|}\sum_{i\in F_f}\big[y_i-((z_i^{(f)})^\top w+b)\big]^2+\alpha\lVert w\rVert^2\right\}.$$

I combine the five scored blocks and choose the smallest pooled absolute error:
$$\mathrm{CV\ MAE}(\alpha)=\frac1{745}\sum_{f=1}^{5}\sum_{i\in V_f}
\left|y_i-(z_i^{(f)})^\top\widehat w_f(\alpha)-\widehat b_f(\alpha)\right|,
\qquad \alpha^*=\operatorname*{arg\,min}_{\alpha\in\mathcal A}\mathrm{CV\ MAE}(\alpha).$$
The grid $\mathcal A$ has **17 positive values from $10^{-6}$ to $10^2$**. Log spacing covers orders of magnitude. This takes **85 fold fits**, followed by the full-training refit, with every candidate scored on the same 745 targets. The solver minimizes squared loss, while I select alpha using MAE. I am comparing squared-error-trained models by the size of their typical absolute misses. RMSE stays a secondary check, not a selection rule I switch to afterward.


`make_ridge_pipeline` creates a fresh pipeline. `fit` learns its medians, scales and coefficients; `predict` applies them without learning from the scored outcomes. The `oof` Series keeps the forecasts aligned with their issue dates. The first fold has 154 fitting rows and the full refit 899, so their sklearn alphas differ even for the same candidate in our convention. I also check that the winning candidate is inside the grid. An endpoint minimum would be a reason to extend the search using training CV before examining validation.
""")

code(r"""
def make_ridge_pipeline(alpha, n_fit):
    '''alpha uses the mean-squared-error convention throughout this notebook.'''
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=n_fit * alpha, fit_intercept=True, solver="svd")),
    ])


# A broad logarithmic grid, specified before examining validation performance.
alpha_grid = np.logspace(-6, 2, 17)
ridge_tuning_rows, ridge_candidate_oof, ridge_fold_maes = [], {}, {}
for alpha in alpha_grid:
    oof = pd.Series(np.nan, index=X_train.index, dtype=float)
    fold_maes = []
    for fit_positions, score_positions in cv_splits["Expanding TimeSeriesSplit"]:
        fit_x, score_x = X_train.iloc[fit_positions], X_train.iloc[score_positions]
        assert target_dates.loc[fit_x.index].max() <= score_x.index.min()
        pipeline = make_ridge_pipeline(alpha, len(fit_x))
        pipeline.fit(fit_x, y_train.loc[fit_x.index])
        predictions = pipeline.predict(score_x)
        oof.loc[score_x.index] = predictions
        fold_maes.append(mean_absolute_error(y_train.loc[score_x.index], predictions))
    evaluated = oof.notna()
    assert oof.index[evaluated].equals(common_cv_dates)
    ridge_tuning_rows.append({"alpha (mean-error convention)": alpha,
                             "Pooled CV MAE": mean_absolute_error(y_train.loc[evaluated], oof.loc[evaluated]),
                             "Pooled CV RMSE": root_mean_squared_error(y_train.loc[evaluated], oof.loc[evaluated])})
    ridge_candidate_oof[float(alpha)] = oof
    ridge_fold_maes[float(alpha)] = fold_maes

ridge_tuning = pd.DataFrame(ridge_tuning_rows).set_index("alpha (mean-error convention)")
selected_alpha = float(ridge_tuning["Pooled CV MAE"].idxmin())
ridge_selected_oof = ridge_candidate_oof[selected_alpha].loc[common_cv_dates]
display(ridge_tuning.round(5))
print(f"Selected alpha: {selected_alpha:g} (mean-error convention)")
print(f"Full-training sklearn alpha: {len(X_train) * selected_alpha:g}")
print("Selection used training-only expanding CV, not July–December validation or 2026.")
assert selected_alpha not in (alpha_grid[0], alpha_grid[-1]), "Extend the grid before inspecting validation"
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 4.4))
fold_mae_matrix = np.array([ridge_fold_maes[float(a)] for a in alpha_grid])
for fold in range(fold_mae_matrix.shape[1]):
    ax.plot(alpha_grid, fold_mae_matrix[:, fold], color=MUTED, alpha=0.3, linewidth=1)
ax.plot(alpha_grid, ridge_tuning["Pooled CV MAE"], color=BLUE, marker="o", markersize=4,
        label="Pooled error on the same 745 forecasts")
ax.axvline(selected_alpha, color=ORANGE, linestyle="--", linewidth=1.5,
           label=f"Selected alpha = {selected_alpha:g}")
ax.set_xscale("log")
ax.set_xlabel("Alpha · mean-squared-error convention")
ax.set_ylabel("MAE (anxiety points)")
ax.set_title("Choose the penalty using training-only time-series CV", pad=14)
ax.legend(loc="best", fontsize=9)
fig.tight_layout()
plt.show()
""")
interp("ridge_tuning")

md(r"""
### 9.2 A reusable evaluator, with clearly defined errors

`ModelEvaluator` gives every procedure the same targets, dates and persistence reference. I label its tables by **target date**: the 1 July row compares the forecast issued on 30 June with the observed 1 July rating. I use three views of the errors. A time plot shows when changes are missed. Grouping by **observed rating** shows whether low or high outcomes are systematically over- or underpredicted. Grouping by **predicted rating** asks whether forecasts at a given level match the eventual average.
For the last check, I fix forecast-bin boundaries at 2, 4, 6 and 8, with open-ended outer bins so all raw predictions are included. Each occupied bin supplies a point:

$$\left(\frac{1}{|B|}\sum_{i\in B}\widehat y_i,\quad
\frac{1}{|B|}\sum_{i\in B}y_i\right).$$

A point near the diagonal means the bin averages agree. Individual errors can still be large, and a sparsely occupied bin tells me little. Empty bins remain visible in the table. This is calibration of a point forecast's averages, not a probability-calibration or uncertainty calculation.
#### Why these error views are different
For observed level $\ell$, take $A_\ell=\{i:y_i=\ell\}$:
$$\mathrm{MAE}_\ell=\frac1{|A_\ell|}\sum_{i\in A_\ell}|\widehat y_i-y_i|,
\qquad \mathrm{Bias}_\ell=\frac1{|A_\ell|}\sum_{i\in A_\ell}(\widehat y_i-y_i).$$
Here bias means **prediction minus observation**. A negative value is underprediction. Errors $+2,-2$ have zero mean bias but MAE 2, so the table shows both measures and the count. This signed-error use of “bias” differs from estimator bias in the earlier bias–variance discussion.
Calibration bins instead depend on the forecast, such as $2\leq\widehat y_i<4$. A point below the diagonal means that bin's predictions average too high; above it means too low. Bin boundaries can affect the picture, so I read the plot with its counts and the overall metrics.
The methods return the tables behind the figures. The constructor also checks exact date alignment: a correct error formula applied to forecasts shifted by a day would still answer the wrong question.
""")

code(r"""
class ModelEvaluator:
    def __init__(self, actual, predictions, persistence):
        if not isinstance(actual, pd.Series) or not isinstance(predictions, pd.DataFrame):
            raise TypeError("Use an observed-target Series and a prediction DataFrame")
        if not actual.index.equals(predictions.index) or not actual.index.equals(persistence.index):
            raise ValueError("Actual, model and persistence dates must match exactly")
        if actual.empty or not actual.index.is_unique or not actual.index.is_monotonic_increasing:
            raise ValueError("Evaluation dates must be nonempty, unique and ordered")
        if not np.isfinite(np.column_stack([actual, predictions, persistence])).all():
            raise ValueError("Evaluation values must be finite")
        self.actual = actual.copy()
        self.predictions = predictions.copy()
        self.persistence = persistence.copy()

    def metrics(self):
        return pd.DataFrame({name: regression_scores(self.actual, values, self.persistence)
                             for name, values in self.predictions.items()}).T

    def errors_by_level(self, model):
        rows = pd.DataFrame({"Observed anxiety": self.actual,
                             "Absolute error": (self.predictions[model] - self.actual).abs(),
                             "Bias": self.predictions[model] - self.actual})
        return rows.groupby("Observed anxiety").agg(
            n=("Bias", "size"), MAE=("Absolute error", "mean"), Bias=("Bias", "mean"))

    def calibration_table(self, model):
        rows = pd.DataFrame({"Prediction": self.predictions[model], "Observed": self.actual})
        rows["Forecast bin"] = pd.cut(rows["Prediction"], [-np.inf, 2, 4, 6, 8, np.inf],
                                       labels=["<2", "2–<4", "4–<6", "6–<8", "≥8"], right=False)
        table = rows.groupby("Forecast bin", observed=False).agg(
            n=("Observed", "size"), Mean_prediction=("Prediction", "mean"),
            Mean_observed=("Observed", "mean"))
        table["Bias"] = table["Mean_prediction"] - table["Mean_observed"]
        return table

    def plot_over_time(self, model):
        fig, ax = plt.subplots(figsize=(10, 4.2))
        ax.plot(self.actual.index, self.actual, color=INK_2, alpha=0.65, linewidth=1.2, label="Observed")
        ax.plot(self.actual.index, self.persistence, color=ORANGE, alpha=0.6, linewidth=1,
                linestyle="--", label="Persistence")
        ax.plot(self.actual.index, self.predictions[model], color=BLUE, linewidth=1.5, label=model)
        ax.set_ylim(-0.4, 10.4)
        ax.set_xlim(self.actual.index.min(), self.actual.index.max())
        ax.set_ylabel("Anxiety (0–10 self-rating)")
        ax.set_xlabel("Target date")
        ax.set_title("Validation: one-day-ahead forecasts with a fixed training fit", pad=14)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.legend(loc="upper left", ncol=3)
        fig.tight_layout()
        return fig

    def plot_errors_by_level(self, model):
        table = self.errors_by_level(model)
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        colors = [ORANGE if v < 0 else BLUE for v in table["Bias"]]
        ax.bar(table.index, table["Bias"], color=colors, width=0.65)
        for level, row in table.iterrows():
            ax.annotate(f"n={int(row['n'])}", (level, row["Bias"]),
                        xytext=(0, -15 if row["Bias"] < 0 else 6), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.axhline(0, color=INK_2, linewidth=1)
        ax.set_xticks(range(11))
        for absent_level in set(range(11)).difference(table.index):
            ax.text(absent_level, 0.2, "n=0", ha="center", fontsize=9, color=MUTED)
        ax.set_xlim(-0.7, 10.7)
        ax.margins(y=0.22)
        ax.set_xlabel("Observed anxiety level")
        ax.set_ylabel("Mean prediction − observation (points)")
        ax.set_title("Where does ridge overpredict or underpredict?", pad=14)
        fig.tight_layout()
        return fig

    def plot_calibration(self, model):
        table = self.calibration_table(model)
        occupied = table.loc[table["n"] > 0]
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        ax.plot([0, 10], [0, 10], color=MUTED, linestyle="--", linewidth=1, label="Equal bin averages")
        ax.scatter(occupied["Mean_prediction"], occupied["Mean_observed"],
                   s=35 + 10 * np.sqrt(occupied["n"]), color=BLUE, zorder=3)
        for i, (_, row) in enumerate(occupied.iterrows()):
            ax.annotate(f"n={int(row['n'])}", (row["Mean_prediction"], row["Mean_observed"]),
                        xytext=(8, 8 if i % 2 == 0 else -15), textcoords="offset points", fontsize=10)
        low = min(0, occupied["Mean_prediction"].min()) - 0.3
        high = max(10, occupied["Mean_prediction"].max()) + 0.3
        ax.set_xlim(low, high)
        ax.set_ylim(-0.3, 10.3)
        ax.set_xlabel("Mean prediction within forecast bin")
        ax.set_ylabel("Mean observed anxiety within forecast bin")
        ax.set_title("Regression calibration check on validation", pad=14)
        ax.legend(loc="upper left", fontsize=9)
        fig.tight_layout()
        return fig
""")

md(r"""
### 9.3 Fit once on training, then forecast the validation period

I now refit the chosen pipeline on all training rows and call `predict` on validation. Observed validation ratings may become history for subsequent forecasts, but they do not update the fitted medians, scales or coefficients during this block. Before scoring, I check the stored medians against the training medians and the scaler means against the **imputed training matrix**. The prediction values are then relabeled by their matching target dates, without shifting them to different outcomes.
The CV minimum helped choose alpha. The July–December score checks it on later dates, but this block will also inform later window and feature choices, so it remains development data.
I will report improvement in two forms: the MAE difference $M_p-M_r$ in anxiety points and skill $(M_p-M_r)/M_p$ relative to persistence. Neither says every forecast improves. Likewise, $R^2$ compares squared errors with the validation outcomes' own mean; it is not a percentage of anxiety explained causally or a classification accuracy.
""")

code(r"""
ridge_pipeline = make_ridge_pipeline(selected_alpha, len(X_train))
ridge_pipeline.fit(X_train, y_train)
ridge_validation_predictions = pd.Series(ridge_pipeline.predict(X_val), index=X_val.index, name="Ridge")

# Verify that the fitted preprocessing contains training-only statistics.
imputer = ridge_pipeline.named_steps["imputer"]
scaler = ridge_pipeline.named_steps["scaler"]
np.testing.assert_allclose(imputer.statistics_, X_train.median().to_numpy())
imputed_training = imputer.transform(X_train)
np.testing.assert_allclose(scaler.mean_, imputed_training.mean(axis=0))
assert ridge_pipeline.named_steps["ridge"].alpha == len(X_train) * selected_alpha
assert imputed_training.shape == X_train.shape

validation_target_index = pd.DatetimeIndex(target_dates.loc[X_val.index], name="target_date")
validation_actual = pd.Series(y_val.to_numpy(), index=validation_target_index, name="Observed")
validation_prediction_table = validation_baselines.copy()
validation_prediction_table["Ridge"] = ridge_validation_predictions
validation_prediction_table.index = validation_target_index
validation_evaluator = ModelEvaluator(validation_actual, validation_prediction_table,
                                      validation_prediction_table["Persistence"])
display(validation_evaluator.metrics().round(4))
print(f"Raw ridge predictions outside 0–10: {int(((ridge_validation_predictions < 0) | (ridge_validation_predictions > 10)).sum())}")
print("Raw forecasts are scored without clipping. No 2026 predictions have been made.")
""")
interp("ridge_validation")

code(r"""
validation_evaluator.plot_over_time("Ridge")
plt.show()
""")
interp("ridge_time_plot")

code(r"""
display(validation_evaluator.errors_by_level("Ridge").round(3))
validation_evaluator.plot_errors_by_level("Ridge")
plt.show()
""")
interp("ridge_level_errors")

code(r"""
calibration_results = validation_evaluator.calibration_table("Ridge")
assert calibration_results["n"].sum() == len(y_val)
display(calibration_results.round(3))
validation_evaluator.plot_calibration("Ridge")
plt.show()
""")
interp("ridge_calibration")

# ---------------------------------------------------------------------------
# 10. Derive and implement exactly the same ridge objective
# ---------------------------------------------------------------------------
md(r"""
<a id="section-10"></a>

## 10. Ridge from scratch: understanding what the solver does

Now that I have a library reference, I can check whether my own implementation recovers the same calculation. I keep the training rows, preprocessing and alpha fixed and solve ridge in two ways: normal equations and gradient descent. Agreement checks the implementation: all three solvers should recover the same model rather than count as three independent forecasting successes.

### 10.1 A linear model as one neuron

The neuron picture is just the prediction equation: multiply inputs by weights, add them and the intercept, then apply the identity $f(z)=z$. The result remains a numerical rating forecast.
The diagram shows three inputs from the actual column order, with dots for the others. All 17 still enter the sum. In the derivations, $X$ means the numeric, imputed and standardized fitting matrix. The code calls it `Z_train` to distinguish it from the raw DataFrame. Its shape is **899 × 17**; $w$ has 17 entries and $y$ has 899 targets. Preprocessing is handled separately from the solver.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 4.4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.6)
ax.axis("off")
inputs = [(3.4, r"$x_1$: current anxiety", r"$x_1w_1$"),
          (2.1, r"$x_5$: sleep quality", r"$x_5w_5$"),
          (0.8, r"$x_{17}$: target weekend", r"$x_{17}w_{17}$")]
for y, label, weight in inputs:
    box = FancyBboxPatch((0.1, y - 0.35), 3.0, 0.7, boxstyle="round,pad=0.05",
                         facecolor="#e8f1fd", edgecolor=BLUE)
    ax.add_patch(box)
    ax.text(1.6, y, label, ha="center", va="center", fontsize=10)
    ax.annotate("", (4.6, 2.1), (3.2, y), arrowprops={"arrowstyle": "->", "color": MUTED})
    ax.text(3.65, (y + 2.1) / 2 + 0.15, weight, ha="center", fontsize=11)
ax.add_patch(plt.Circle((5.0, 2.1), 0.5, facecolor="#fff0e7", edgecolor=ORANGE))
ax.text(5, 2.1, r"$\sum+b$", ha="center", va="center", fontsize=14)
ax.text(1.6, 2.75, r"$\vdots$", ha="center", va="center", fontsize=13)
ax.text(1.6, 1.45, r"$\vdots$", ha="center", va="center", fontsize=13)
ax.annotate("", (6.25, 2.1), (5.55, 2.1), arrowprops={"arrowstyle": "->", "color": MUTED})
ax.text(7.0, 2.1, "$f(z)=z$\nIdentity", ha="center", va="center", fontsize=12)
ax.annotate("", (8.6, 2.1), (7.8, 2.1), arrowprops={"arrowstyle": "->", "color": MUTED})
ax.text(9.1, 2.1, r"$\widehat a_{t+1}$", ha="center", va="center", fontsize=15)
ax.set_title("One weighted sum produces a numerical forecast", pad=10)
ax.text(0.1, 4.2, "Three inputs shown; the sum includes all 17 individual weighted inputs.",
        fontsize=10, color=INK_2)
fig.tight_layout()
plt.show()
""")

md(r"""
### 10.2 Derive the gradients from the residuals

Take residual $r=\mathbf y-Xw-b\mathbf1_n$. Then

$$J(w,b)=\frac1n r^\top r+\alpha w^\top w.$$

For one row, $r_i=y_i-\sum_jx_{ij}w_j-b$. Its derivative with respect to $w_j$ is $-x_{ij}$, so the chain rule gives $\partial r_i^2/\partial w_j=-2x_{ij}r_i$. Add those contributions and differentiate the penalty:

$$\frac{\partial J}{\partial w_j}=-\frac2n\sum_i x_{ij}r_i+2\alpha w_j,
\qquad \boxed{\nabla_wJ=-\frac2nX^\top r+2\alpha w.}$$

The data term changes weights to reduce residuals. The penalty term pulls weights toward zero when subtracted in an update. On its own it would give $w\leftarrow(1-2\eta\alpha)w$; the full update also responds to the observations.

The dimensions agree: $X^\top$ is $17\times899$, so multiplying by 899 residuals produces one gradient entry per coefficient. The $1/n$ scales the data term, not the penalty term under our convention.

The intercept has no penalty, and each residual changes at rate $-1$:

$$\frac{\partial J}{\partial b}=-\frac2n\mathbf 1_n^\top r=-2\operatorname{mean}(r).$$

Gradient descent subtracts these derivatives: $w\leftarrow w-\eta\nabla_wJ$ and $b\leftarrow b-\eta\,\partial J/\partial b$. Both gradients must be evaluated at the same current parameters. Eta sets the numerical step size; alpha changes the statistical objective.

For the test matrix below, start with weights $(0.3,-0.2)$, intercept 1.1 and alpha 0.07. Predictions are $[1,1.3,2.5,2]$, giving residuals $[1,-0.3,2.5,2]$. The formulas give

$$\nabla_wJ=[-10.158,-2.478]^\top,\qquad \frac{\partial J}{\partial b}=-2.6.$$

A step of 0.01 would move the weights to $(0.40158,-0.17522)$ and the intercept to 1.126. Those are arithmetic-test values. The actual fitting step is chosen from the training curvature below. I check the derivatives with central finite differences: perturb one parameter up and down, calculate the two losses and divide their difference by $2\epsilon$. The test includes nonzero feature means and intercept so a mistake cannot disappear through centering. Its explicit tolerance allows for rounding. I keep residuals as observation minus prediction here; the diagnostic bias in Section 9 uses the opposite sign.
""")

code(r"""
def ridge_gradient(X, y, w, b, alpha):
    residual = y - (X @ w + b)
    return -2 * X.T @ residual / len(y) + 2 * alpha * w, -2 * residual.mean()


grad_X = np.array([[1., 2.], [2., 2.], [4., -1.], [5., 3.]])
grad_y = np.array([2., 1., 5., 4.])
grad_w, grad_b, grad_alpha = np.array([0.3, -0.2]), 1.1, 0.07
analytic_w, analytic_b = ridge_gradient(grad_X, grad_y, grad_w, grad_b, grad_alpha)
epsilon = 1e-6
numeric_w = np.zeros_like(grad_w)
for j in range(len(grad_w)):
    step = np.zeros_like(grad_w)
    step[j] = epsilon
    plus = ridge_loss_components(grad_X, grad_y, grad_w + step, grad_b, grad_alpha)["Objective"]
    minus = ridge_loss_components(grad_X, grad_y, grad_w - step, grad_b, grad_alpha)["Objective"]
    numeric_w[j] = (plus - minus) / (2 * epsilon)
numeric_b = (ridge_loss_components(grad_X, grad_y, grad_w, grad_b + epsilon, grad_alpha)["Objective"]
             - ridge_loss_components(grad_X, grad_y, grad_w, grad_b - epsilon, grad_alpha)["Objective"]) / (2 * epsilon)
np.testing.assert_allclose(analytic_w, numeric_w, rtol=1e-6, atol=1e-7)
np.testing.assert_allclose(analytic_b, numeric_b, rtol=1e-6, atol=1e-7)
print("Central finite differences agree with both analytic gradients.")
""")

md(r"""
### 10.3 Remove the intercept algebraically, then solve for the weights

For fixed weights, the best intercept is $b=\overline y-\overline x^\top w$. Substituting it lets me optimize only the slopes.

Define $X_c=X-\mathbf1_n\overline x^\top$ and $y_c=\mathbf y-\overline y\mathbf1_n$, using fitting means. The residual becomes

$$\mathbf y-Xw-b\mathbf 1_n
=\big(\mathbf y-\overline y\mathbf 1_n\big)
-\big(X-\mathbf 1_n\overline x^\top\big)w
=y_c-X_cw,$$

Centering has removed the intercept from the optimization, while keeping enough information to recover it. The objective is

$$J_c(w)=\frac1n\lVert y_c-X_cw\rVert^2+\alpha\lVert w\rVert^2.$$

Set its gradient to zero and rearrange:

$$-\frac2n X_c^\top(y_c-X_cw)+2\alpha w=0
\quad\Longrightarrow\quad
(X_c^\top X_c+n\alpha I_d)w=X_c^\top y_c.$$

The solution is

$$\boxed{\widehat w=(X_c^\top X_c+n\alpha I_d)^{-1}X_c^\top y_c,
\qquad \widehat b=\overline y-\overline x^\top\widehat w.}$$

The inverse is useful notation; the implementation solves the linear system with `np.linalg.solve`. For positive alpha, $v^\top Av=\|X_cv\|^2+n\alpha\|v\|^2>0$ for nonzero $v$, so the system remains positive definite even with overlapping or constant columns.

The identity matrix is $17\times17$. There is no intercept coefficient hidden in it, since centering already handled the intercept. Penalizing a column of ones would change the problem.

`RidgeScratch` requires positive alpha. Section 9's grid meets that condition. The later experiments also include alpha zero, for which `LeastSquaresScratch` uses a rank-aware least-squares solve; its sklearn reference is `LinearRegression`. I cache $G=X_c^\top X_c/n$ and $q=X_c^\top y_c/n$. Then the normal equations are $(G+\alpha I)w=q$, and the gradient is $2(Gw-q)+2\alpha w$. These small training summaries avoid multiplying through all 899 rows at every update. This is full-batch gradient descent, not stochastic fitting. The class stores input and target means even when the inputs were standardized already, so it also works on the noncentered test case. The recovered intercept restores the original target level at prediction time.

### 10.4 Choose a stable step and check convergence

The centered Hessian is $H=2(G+\alpha I)$. If its largest eigenvalue is $L=2[\lambda_{\max}(G)+\alpha]$, I use learning rate $\eta=1/L$. It comes from the fitting inputs and alpha, without using validation outcomes. The Hessian describes curvature. Positive alpha makes every eigenvalue positive, so this quadratic has a unique minimizing slope vector. Starting at zero is enough; there are no competing local minima to search.

For error $e^{(k)}=w^{(k)}-\widehat w$, an update gives

$$e^{(k+1)}=(I_d-\eta H)e^{(k)}.$$

In a Hessian eigen-direction, the multiplier is $1-\eta\lambda$. At our step size it lies between zero and one, so error contracts. Different curvatures can still produce slow directions. Alpha can improve conditioning, but I choose it for prediction quality rather than solver speed. At zero weights, the recovered intercept is $\overline y$: the initial prediction is the training-mean baseline. Updates learn which contributions help move away from it. I stop when the largest absolute gradient component, $\|\nabla J_c\|_\infty$, is at most $10^{-10}$. Hitting the iteration limit raises an error instead.

The history records iterations 0–99, every 50 afterward and the final state, so the plot uses actual update counts. A falling loss alone would not tell me whether I reached the minimum; the gradient check does. That numerical tolerance says nothing about the accuracy of tomorrow's forecast.
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 3.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 3.4)
ax.axis("off")
steps = [(0.1, "Predict", r"$\widehat y=X_cw$"), (2.7, "Measure", r"$r=y_c-\widehat y$"),
         (5.3, "Differentiate", r"$g=-2X_c^Tr/n+2\alpha w$"),
         (7.9, "Update", r"$w\leftarrow w-\eta g$")]
for x, title, equation in steps:
    box = FancyBboxPatch((x, 1.4), 1.85, 1.05, boxstyle="round,pad=0.05",
                         facecolor="#e8f1fd", edgecolor=BLUE)
    ax.add_patch(box)
    ax.text(x + 0.925, 2.12, title, ha="center", fontsize=11, weight="bold")
    ax.text(x + 0.925, 1.7, equation, ha="center", fontsize=9)
for left, right in [(1.98, 2.62), (4.58, 5.22), (7.18, 7.82)]:
    ax.annotate("", (right, 1.93), (left, 1.93), arrowprops={"arrowstyle": "->", "color": MUTED})
ax.annotate("", (1.0, 1.33), (8.8, 1.33),
            arrowprops={"arrowstyle": "->", "color": ORANGE, "connectionstyle": "arc3,rad=-0.13"})
ax.text(5, 0.15, "Repeat until the gradient is small; recover the intercept from training means.",
        ha="center", fontsize=10, color=INK_2)
ax.set_title("Gradient descent repeats the same four calculations", pad=12)
fig.tight_layout()
plt.show()
""")

code(r"""
class MedianStandardizerScratch:
    "Column medians, means and population standard deviations from fitting rows."
    def __init__(self, scale=True):
        self.scale = scale

    def fit(self, X):
        X = np.asarray(X,dtype=float)
        if X.ndim != 2 or not len(X) or np.isinf(X).any():
            raise ValueError("Expected nonempty numeric X; missing values may be NaN")
        self.n_features_in_ = X.shape[1]
        self.medians_ = np.array([np.median(column[~np.isnan(column)])
            if (~np.isnan(column)).any() else 0. for column in X.T])
        filled = np.where(np.isnan(X),self.medians_,X)
        self.mean_ = filled.mean(axis=0)
        std = np.sqrt(np.mean((filled-self.mean_)**2,axis=0))
        self.scale_ = np.where(std==0,1.,std)
        return self

    def transform(self, X):
        if not hasattr(self,"medians_"):
            raise ValueError("Fit on training rows first")
        X = np.asarray(X,dtype=float)
        if X.ndim != 2 or X.shape[1]!=self.n_features_in_ or np.isinf(X).any():
            raise ValueError("Input must match the fitted feature layout")
        filled = np.where(np.isnan(X),self.medians_,X)
        return (filled-self.mean_)/self.scale_ if self.scale else filled

class LeastSquaresScratch:
    "Unpenalized, centered least squares; lstsq handles rank-deficient columns."
    def fit(self, X, y):
        X, y = np.asarray(X,dtype=float), np.asarray(y,dtype=float)
        if X.ndim!=2 or y.shape!=(len(X),) or not len(y) or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Expected finite X (n,d) and observed y (n,)")
        self.n_features_in_ = X.shape[1]
        self.coef_ = np.linalg.lstsq(X-X.mean(axis=0),y-y.mean(),rcond=None)[0]
        self.intercept_ = float(y.mean()-X.mean(axis=0)@self.coef_)
        return self

    def predict(self, X):
        if not hasattr(self,"coef_"):
            raise ValueError("Fit before predicting")
        X = np.asarray(X,dtype=float)
        if X.ndim!=2 or X.shape[1]!=self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Prediction matrix must be finite with the fitted columns")
        return X@self.coef_+self.intercept_

class RidgeScratch:
    def __init__(self, alpha, method="closed_form", tolerance=1e-10, max_iter=100000):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("This ridge implementation requires a positive finite alpha")
        if method not in {"closed_form", "gradient_descent"}:
            raise ValueError("Choose closed_form or gradient_descent")
        if tolerance <= 0 or max_iter < 1:
            raise ValueError("Convergence controls must be positive")
        self.alpha, self.method = float(alpha), method
        self.tolerance, self.max_iter = tolerance, max_iter

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (X.shape[0],) or len(y) == 0:
            raise ValueError("Expected a nonempty (n, d) matrix and (n,) targets")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Impute inputs before fitting; targets must be observed")
        self.n_features_in_ = X.shape[1]
        self.x_mean_, self.y_mean_ = X.mean(axis=0), float(y.mean())
        Xc, yc = X - self.x_mean_, y - self.y_mean_
        gram, rhs = Xc.T @ Xc / len(y), Xc.T @ yc / len(y)
        self.loss_history_, self.iteration_history_, self.gradient_history_ = [], [], []
        if self.method == "closed_form":
            self.coef_ = np.linalg.solve(gram + self.alpha * np.eye(X.shape[1]), rhs)
            self.n_iter_ = 0
        else:
            self.coef_ = np.zeros(X.shape[1])
            largest_curvature = 2 * (np.linalg.eigvalsh(gram).max() + self.alpha)
            self.learning_rate_ = 1 / largest_curvature
            for iteration in range(self.max_iter + 1):
                gradient = 2 * (gram @ self.coef_ - rhs) + 2 * self.alpha * self.coef_
                converged = np.max(np.abs(gradient)) <= self.tolerance
                if iteration < 100 or iteration % 50 == 0 or converged or iteration == self.max_iter:
                    loss = np.mean((yc - Xc @ self.coef_) ** 2) + self.alpha * (self.coef_ @ self.coef_)
                    self.iteration_history_.append(iteration)
                    self.loss_history_.append(float(loss))
                    self.gradient_history_.append(float(np.max(np.abs(gradient))))
                if converged:
                    self.n_iter_ = iteration
                    break
                if iteration == self.max_iter:
                    raise RuntimeError("Gradient descent did not converge; inspect the controls")
                self.coef_ -= self.learning_rate_ * gradient
        self.intercept_ = self.y_mean_ - self.x_mean_ @ self.coef_
        self.gradient_norm_ = float(np.max(np.abs(2 * (gram @ self.coef_ - rhs) + 2 * self.alpha * self.coef_)))
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise ValueError("Fit the model before predicting")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Prediction inputs must be finite and have the fitted feature count")
        return X @ self.coef_ + self.intercept_
""")

md(r"""
### 10.5 Check the implementation before interpreting coefficients

The small test matrix has nonzero means, a constant column and two identical columns. They check several possible failure points: centering should remove the constant contribution, redundant columns should not break positive-alpha ridge, and the intercept must be recovered correctly. Both scratch methods use the same $n\alpha$ conversion as the library reference. I also implement preprocessing in `MedianStandardizerScratch`: calculate fitting medians, fill missing values, then calculate means and population standard deviations. Constant columns use scale 1; wholly missing fitting columns use zero. Held-out rows use those stored statistics. I check the resulting arrays against Section 9's preprocessing before comparing the solvers.
`LeastSquaresScratch` covers alpha zero separately. It centers the inputs, solves the rank-aware least-squares problem with NumPy and restores the intercept. The redundant-column test checks that limit against sklearn too.

#### Reading the scratch class against the equations

| Code | Mathematical role |
|---|---|
| `self.x_mean_`, `self.y_mean_` | Store $\overline x,\overline y$ from the fitting data |
| `Xc`, `yc` | Form the centered inputs and targets |
| `gram`, `rhs` | Cache $G=X_c^\top X_c/n$ and $q=X_c^\top y_c/n$ |
| `np.linalg.solve(gram + alpha * I, rhs)` | Solve the ridge normal equations |
| `gradient = 2 * (gram @ coef - rhs) + 2 * alpha * coef` | Evaluate the same centered ridge gradient |
| `coef -= learning_rate * gradient` | Move against that gradient |
| `y_mean - x_mean @ coef` | Recover the unpenalized intercept |
| `X @ coef + intercept` | Forecast in the original target units |



For the journal fit, I compare coefficients, intercepts and validation predictions using `np.allclose`, whose condition is approximately $|a-b|\leq\mathrm{atol}+\mathrm{rtol}|b|$. Floating-point solutions should agree within stated tolerances, not necessarily bit for bit. Checking predictions also catches a small coefficient discrepancy amplified by an input. I also print the maximum prediction difference, since a rounded table can hide small discrepancies.
""")

code(r"""
check_X = np.array([[2., 2., 1.], [3., 3., 1.], [5., 5., 1.], [7., 7., 1.]])
check_y, check_alpha = np.array([3., 4., 6., 7.]), 0.2
check_reference = Ridge(alpha=len(check_y) * check_alpha, solver="svd").fit(check_X, check_y)
for method in ["closed_form", "gradient_descent"]:
    checked = RidgeScratch(check_alpha, method=method).fit(check_X, check_y)
    np.testing.assert_allclose(checked.coef_, check_reference.coef_, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(checked.intercept_, check_reference.intercept_, atol=1e-8, rtol=1e-7)
    np.testing.assert_allclose(checked.predict(check_X), check_reference.predict(check_X), atol=1e-8, rtol=1e-7)
from sklearn.linear_model import LinearRegression
ols_scratch_check = LeastSquaresScratch().fit(check_X,check_y)
ols_library_check = LinearRegression().fit(check_X,check_y)
np.testing.assert_allclose(ols_scratch_check.predict(check_X),ols_library_check.predict(check_X),atol=1e-10)
print("Passed: nonzero means, unpenalized intercept, constant and duplicate columns; rank-deficient OLS limit.")

scratch_preprocessor = MedianStandardizerScratch().fit(X_train)
Z_train = scratch_preprocessor.transform(X_train)
Z_val = scratch_preprocessor.transform(X_val)
np.testing.assert_allclose(Z_train,scaler.transform(imputer.transform(X_train)),atol=1e-12)
np.testing.assert_allclose(Z_val,scaler.transform(imputer.transform(X_val)),atol=1e-12)
# An entirely missing column and a constant column have explicit behavior.
preprocess_check = MedianStandardizerScratch().fit([[np.nan,2.],[np.nan,2.]])
np.testing.assert_allclose(preprocess_check.transform([[np.nan,2.]]),[[0.,0.]])
assert Z_train.shape[1] == Z_val.shape[1] == 17
ridge_closed = RidgeScratch(selected_alpha, method="closed_form").fit(Z_train, y_train)
ridge_gd = RidgeScratch(selected_alpha, method="gradient_descent").fit(Z_train, y_train)
sklearn_ridge = ridge_pipeline.named_steps["ridge"]

for scratch in [ridge_closed, ridge_gd]:
    np.testing.assert_allclose(scratch.coef_, sklearn_ridge.coef_, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(scratch.intercept_, sklearn_ridge.intercept_, rtol=1e-7, atol=1e-8)
    np.testing.assert_allclose(scratch.predict(Z_val), ridge_validation_predictions, rtol=1e-7, atol=1e-8)
assert np.all(np.diff(ridge_gd.loss_history_) <= 1e-10)
assert ridge_gd.gradient_norm_ <= ridge_gd.tolerance
print(f"Gradient descent converged after {ridge_gd.n_iter_:,} updates; step size = {ridge_gd.learning_rate_:.6g}.")
print(f"Final maximum absolute gradient: {ridge_gd.gradient_norm_:.3g}")
print(f"Maximum validation prediction difference (GD vs sklearn): "
      f"{np.max(np.abs(ridge_gd.predict(Z_val) - ridge_validation_predictions)):.3g}")
""")

code(r"""
closed_objective = ridge_loss_components(Z_train, y_train.to_numpy(), ridge_closed.coef_,
                                         ridge_closed.intercept_, selected_alpha)["Objective"]
fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
axes[0].plot(ridge_gd.iteration_history_, ridge_gd.loss_history_, color=BLUE, label="Gradient descent")
axes[0].axhline(closed_objective, color=ORANGE, linestyle="--", label="Closed-form objective")
axes[0].set_ylabel("Training objective")
axes[0].set_title("Gradient descent reaches the direct solution", pad=14)
axes[0].legend()
axes[1].semilogy(ridge_gd.iteration_history_, ridge_gd.gradient_history_, color=BLUE,
                 label="Largest absolute gradient component")
axes[1].axhline(ridge_gd.tolerance, color=ORANGE, linestyle="--", label="Stopping tolerance")
axes[1].set_xlabel("Gradient-descent updates")
axes[1].set_ylabel("Gradient size (log scale)")
axes[1].legend(fontsize=9)
fig.tight_layout()
plt.show()
""")
interp("ridge_scratch_convergence")

code(r"""
coefficient_comparison = pd.DataFrame({
    "Domain": builder.feature_dictionary.loc[X_train.columns, "domain"],
    "Gradient descent": ridge_gd.coef_,
    "Closed form": ridge_closed.coef_,
    "sklearn": sklearn_ridge.coef_,
}, index=X_train.columns)
coefficient_comparison.loc["Intercept"] = ["unpenalized", ridge_gd.intercept_, ridge_closed.intercept_, sklearn_ridge.intercept_]
coefficient_comparison["Max absolute difference"] = coefficient_comparison[
    ["Gradient descent", "Closed form", "sklearn"]].max(axis=1) - coefficient_comparison[
    ["Gradient descent", "Closed form", "sklearn"]].min(axis=1)
display(coefficient_comparison.round(8))

scratch_validation_scorecard = pd.DataFrame({
    "sklearn": regression_scores(y_val, ridge_validation_predictions, validation_baselines["Persistence"]),
    "Closed form": regression_scores(y_val, ridge_closed.predict(Z_val), validation_baselines["Persistence"]),
    "Gradient descent": regression_scores(y_val, ridge_gd.predict(Z_val), validation_baselines["Persistence"]),
}).T
display(scratch_validation_scorecard.round(6))
""")
interp("ridge_scratch_coefficients")

md(r"""
### 10.6 What this comparison establishes

The derivative check tests the gradient. The small matrix tests centering, the intercept and redundant inputs. The journal comparison checks preprocessing, penalty normalization and the two solvers together. The loss and gradient histories show that the iterative method reached its tolerance. The numerical discrepancies are around $10^{-10}$ points, while validation MAE is about 1.3 points. More iterations will not fix errors on that scale. Improving the forecast would require a useful change to the inputs or model, supported by later-date evaluation. Next I compare windows and horizons, then test whether habits add beyond history. This seven-day, one-day-ahead fit remains the reference for those experiments. Its coefficient signs alone do not answer the habit question.
""")

# ---------------------------------------------------------------------------
# 11. Compare windows and horizons on development data
# ---------------------------------------------------------------------------
md(r"""
<a id="section-11"></a>

## 11. Window and horizon experiments

I started with seven days of history. Here I check whether a shorter or longer window helps, and how much harder it is to forecast three days ahead. I tune each configuration within training and compare it on **the same 184 validation targets**. These experiments do not score 2026.

### 11.1 What changes, and what stays fixed?

At horizon $h$, the target is $y_t^{(h)}=a_{t+h}$. A three-day forecast uses what was available three evenings before that target. Persistence must also use that issue date's rating: $\widehat a_{t+3}=a_t$. The lookbacks are nested: $k=1$ uses today's anxiety; $k=3$ adds its three-day summary; $k=7$ adds the weekly summary; and $k=14$ adds a fourteen-day summary. Coverage columns follow the same windows. I am adding history summaries, not substituting four versions of one column. Lifestyle and calendar inputs stay fixed, including sleep decay 0.8 and threshold 3. The sleep recurrence can remember beyond $k$; this experiment changes the anxiety windows, not every input's memory.

### 11.2 Make the comparisons fair in calendar time

Longer windows lose more early examples. I intersect eligible target dates across all eight forecasting configurations so that each comparison uses the same outcomes. Issue dates still differ with the horizon. Label availability needs care too. A forecast for 1 July issued three days ahead is made on 28 June. Its model cannot use 29 or 30 June targets. I apply that conservative fitting cutoff to every configuration here. Inside CV I similarly remove labels arriving after the earliest issue time in the next scored block. Actual dates handle missing-calendar positions more reliably than a fixed row gap. Each candidate still minimizes $\mathrm{MSE}+\alpha\|w\|^2$, with alpha selected by training-CV MAE. Validation compares the resulting configurations. Its best score benefits from that comparison, so it remains a development result.
""")

code(r"""
development_daily = clean.loc[:VALIDATION_END].copy()
development_anxiety = development_daily["anxiety_level"]
from sklearn.linear_model import LinearRegression

# Include the unregularized limit explicitly alongside positive ridge penalties.
EXPERIMENT_ALPHAS = np.r_[0., np.logspace(-6, 4, 21)]


def make_experiment_pipeline(alpha, n_fit):
    model = make_ridge_pipeline(alpha, n_fit)
    if alpha == 0:
        model.set_params(ridge=LinearRegression())
    return model


def build_development_task(lookback, horizon):
    # h=0 is a separately labeled association diagnostic, never a forecasting choice.
    task_builder = FeatureBuilder(lookback=lookback, horizon=max(1, horizon), sleep_decay=SLEEP_DECAY)
    features, target, dates = task_builder.build(development_daily)
    dictionary = task_builder.feature_dictionary.copy()
    if horizon == 0:
        features = features.loc[:, dictionary["domain"].ne("history")]
        dictionary = dictionary.loc[features.columns]
        features["target_is_weekend"] = (features.index.dayofweek >= 5).astype(float)
        target = development_anxiety.copy()
        dates["target_date"] = features.index
        dates["target_in_calendar"] = True
    usable = dates["full_window"] & dates["target_in_calendar"] & target.notna()
    issue_dates = features.index[usable]
    target_index = pd.DatetimeIndex(dates.loc[usable, "target_date"], name="target_date")
    features = features.loc[usable].copy()
    features.index = target_index
    target = pd.Series(target.loc[usable].to_numpy(), index=target_index, name="Observed")
    np.testing.assert_array_equal(target, development_anxiety.reindex(target_index))
    assert (target_index - issue_dates == pd.Timedelta(days=horizon)).all()
    return {"X": features, "y": target, "dictionary": dictionary, "h": horizon, "k": lookback}


def available_date_splits(target_index, horizon, n_splits=5):
    folds = []
    for fit, score in expanding_window_splits(len(target_index), n_splits):
        first_issue = target_index[score].min() - pd.Timedelta(days=horizon)
        fit = fit[target_index[fit] <= first_issue]
        assert len(fit) and target_index[fit].max() <= first_issue
        folds.append((fit, score))
    return folds


def tune_development_ridge(features, targets, folds):
    # Every alpha gets fresh fold-specific imputation, scaling and coefficients.
    scored_positions = np.concatenate([score for _, score in folds])
    best = None
    records = []
    for alpha in EXPERIMENT_ALPHAS:
        oof = pd.Series(np.nan, index=features.index)
        for fit, score in folds:
            model = make_experiment_pipeline(float(alpha), len(fit))
            model.fit(features.iloc[fit], targets.iloc[fit])
            oof.iloc[score] = model.predict(features.iloc[score])
        mae = mean_absolute_error(targets.iloc[scored_positions], oof.iloc[scored_positions])
        records.append({"alpha": alpha, "CV MAE": mae})
        if best is None or mae < best["mae"]:
            best = {"alpha": float(alpha), "mae": mae, "oof": oof}
    best["search"] = pd.DataFrame(records)
    return best


def horizon_baselines(fit_y, target_index, horizon):
    issue_dates = target_index - pd.Timedelta(days=horizon)
    context = pd.DataFrame({"anxiety_today": development_anxiety.reindex(issue_dates).to_numpy(),
                            "anxiety_mean_7d": development_anxiety.rolling(7, min_periods=1).mean()
                                                .reindex(issue_dates).to_numpy()}, index=issue_dates)
    result = baseline_predictions(fit_y, context, development_anxiety)
    result.index = target_index
    return result


forecast_tasks = {(k, h): build_development_task(k, h) for h in [1, 3] for k in [1, 3, 7, 14]}
common_task_dates = next(iter(forecast_tasks.values()))["X"].index
for task in forecast_tasks.values():
    common_task_dates = common_task_dates.intersection(task["X"].index)
common_task_dates = common_task_dates.sort_values()
c4_validation_dates = common_task_dates[(common_task_dates > TRAIN_END) & (common_task_dates <= VALIDATION_END)]
first_three_day_issue = c4_validation_dates.min() - pd.Timedelta(days=3)
c4_training_dates = common_task_dates[common_task_dates <= min(TRAIN_END, first_three_day_issue)]
c4_folds = available_date_splits(c4_training_dates, horizon=3)
assert len(c4_validation_dates) == 184
assert c4_training_dates.max() <= first_three_day_issue
print(f"Common fitting targets: {len(c4_training_dates)}, {c4_training_dates.min().date()}–{c4_training_dates.max().date()}")
print(f"Common validation targets: {len(c4_validation_dates)}, {c4_validation_dates.min().date()}–{c4_validation_dates.max().date()}")
display(pd.DataFrame([{"Fold": f, "Fit rows": len(fit), "Validation rows": len(score),
                       "Last fitting target": c4_training_dates[fit].max().date(),
                       "Earliest issue time (h=3)": (c4_training_dates[score].min() - pd.Timedelta(days=3)).date()}
                      for f, (fit, score) in enumerate(c4_folds, 1)]).set_index("Fold"))
""")

code(r"""
c4_records, c4_predictions, c4_models, c4_searches = [], {}, {}, {}
c4_baselines = {h: horizon_baselines(forecast_tasks[(7, h)]["y"].loc[c4_training_dates],
                                    c4_validation_dates, h) for h in [1, 3]}
for (k, h), task in forecast_tasks.items():
    fit_x, fit_y = task["X"].loc[c4_training_dates], task["y"].loc[c4_training_dates]
    choice = tune_development_ridge(fit_x, fit_y, c4_folds)
    model = make_experiment_pipeline(choice["alpha"], len(fit_x)).fit(fit_x, fit_y)
    prediction = pd.Series(model.predict(task["X"].loc[c4_validation_dates]), index=c4_validation_dates)
    scores = regression_scores(task["y"].loc[c4_validation_dates], prediction, c4_baselines[h]["Persistence"])
    c4_records.append({"h": h, "k": k, "Features": fit_x.shape[1], "alpha": choice["alpha"],
                       "Training CV MAE": choice["mae"], **scores})
    c4_predictions[(k, h)], c4_models[(k, h)], c4_searches[(k, h)] = prediction, model, choice["search"]
c4_results = pd.DataFrame(c4_records).set_index(["h", "k"])
c4_display = c4_results.round(4)
c4_display["alpha"] = c4_results["alpha"].map(lambda a: "0 (OLS)" if a == 0 else f"{a:.3g}")
display(c4_display)

baseline_rows = []
for h, predictions in c4_baselines.items():
    actual = forecast_tasks[(7, h)]["y"].loc[c4_validation_dates]
    for name, prediction in predictions.items():
        baseline_rows.append({"h": h, "Baseline": name, **regression_scores(actual, prediction, predictions["Persistence"])})
c4_baseline_scores = pd.DataFrame(baseline_rows).set_index(["h", "Baseline"])
display(c4_baseline_scores.round(4))
print("Window and horizon forecasts scored on validation only; alpha choices came from training-only CV.")
""")

code(r"""
mae_grid = c4_results["MAE"].unstack("k").loc[[1, 3], [1, 3, 7, 14]]
fig, ax = plt.subplots(figsize=(8.5, 3.8))
image_map = ax.imshow(mae_grid.to_numpy(), cmap="Blues", aspect="auto")
for row, h in enumerate(mae_grid.index):
    for column, k in enumerate(mae_grid.columns):
        mae = c4_results.loc[(h, k), "MAE"]
        skill = c4_results.loc[(h, k), "Skill vs persistence"]
        color = "white" if image_map.norm(mae) > 0.55 else INK
        ax.text(column, row, f"MAE {mae:.3f}\nSkill {skill:+.1%}", ha="center", va="center", fontsize=11, color=color)
ax.set_xticks(range(4), [f"k = {k}" for k in mae_grid.columns])
ax.set_yticks([0, 1], ["h = 1\nTomorrow", "h = 3\nThree days ahead"])
ax.set_xlabel("Anxiety-summary lookback (calendar days)")
ax.set_title("Same validation targets, different information windows", pad=14)
ax.grid(False)
fig.colorbar(image_map, ax=ax, label="Validation MAE (anxiety points)", shrink=0.85)
fig.tight_layout()
plt.show()
""")
interp("c4_forecasts")

md(r"""
### 11.3 Why $h=0$ is a separate diagnostic

Same-evening habits and anxiety describe the same day. Without recording timestamps, I cannot establish that all those habits were available before the rating. This is therefore a retrospective association check, not another tomorrow forecast. I remove **every anxiety-history column**, including missingness and coverage, so the target cannot reappear as an input. The calendar flag is recomputed for that same day.
With history removed, the four lookbacks differ only in initial eligibility. I check their remaining input values on common dates and fit one representative configuration. A same-day persistence forecast would copy the target itself, so the comparison uses the training mean instead.
""")

code(r"""
same_day_tasks = {k: build_development_task(k, 0) for k in [1, 3, 7, 14]}
for k, task in same_day_tasks.items():
    pd.testing.assert_frame_equal(task["X"].loc[common_task_dates], same_day_tasks[14]["X"].loc[common_task_dates])
    assert not task["dictionary"]["domain"].eq("history").any()
same_day_task = same_day_tasks[14]
same_day_choice = tune_development_ridge(same_day_task["X"].loc[c4_training_dates],
                                         same_day_task["y"].loc[c4_training_dates], c4_folds)
same_day_model = make_experiment_pipeline(same_day_choice["alpha"], len(c4_training_dates)).fit(
    same_day_task["X"].loc[c4_training_dates], same_day_task["y"].loc[c4_training_dates])
same_day_prediction = same_day_model.predict(same_day_task["X"].loc[c4_validation_dates])
same_day_mean = np.full(len(c4_validation_dates), same_day_task["y"].loc[c4_training_dates].mean())
same_day_scores = regression_scores(same_day_task["y"].loc[c4_validation_dates], same_day_prediction, same_day_mean)
same_day_scores["Skill vs training mean"] = same_day_scores.pop("Skill vs persistence")
display(pd.DataFrame([same_day_scores], index=["h=0: retrospective lifestyle + calendar diagnostic"]).round(4))
print(f"Same-day inputs: {same_day_task['X'].shape[1]}; alpha: {same_day_choice['alpha']:g}. No anxiety-history inputs.")
""")
interp("c4_same_day")

md(r"""
### 11.4 A window decision is conditional on this experiment

A lower same-day error would not be a reason to abandon the tomorrow question. Likewise, the tiny difference between the one-day-ahead windows does not identify a uniquely best memory length. These fits use fewer training targets than Section 9 because the common dates accommodate both fourteen-day history and a three-day issue time. The alpha grid also extends to $10^4$ and includes zero through rank-aware least squares. A minimum at zero is then reported as OLS rather than presented as a precisely chosen positive penalty. The positive-alpha scratch ridge remains a separate solver.
For the feature ablation I keep the original **$k=7,h=1$** reference. That gives a stable setup for asking whether habits add to history. The window results remain available as development evidence, but I do not change that reference for a 0.003-point difference. Comparisons within this table are cleaner than attributing a difference from Section 9 entirely to the window.
""")

# ---------------------------------------------------------------------------
# 12. Nested training-only ablations
# ---------------------------------------------------------------------------
md(r"""
<a id="section-12"></a>

## 12. Do habits add beyond anxiety history? Feature ablation

This gets closest to the question I started with. The full model beat persistence, but it also had more flexible anxiety summaries. To find out whether habits helped, I need a tuned model with the same history and no lifestyle inputs.

### 12.1 Remove a domain completely

I keep the seven-day, one-day-ahead setup and the original 899 training examples. Every candidate includes the target-weekend flag as a shared control. History includes today's anxiety, its averages and their missingness/coverage columns. Lifestyle includes sleep, exercise and socializing with their companions. Removing sleep removes both ratings, current flags, accumulated shortfall and its missing-input weight. Leaving a companion behind would let the model keep some of the supposedly removed information. Each feature set gets its own imputer, scaler, weights and training-selected alpha. A smaller model needs the chance to adapt after inputs are removed.

### 12.2 Tune inside the fold that will evaluate the feature set

Choosing alpha and reporting its best score on the same folds makes the score look favorable. I use **nested expanding CV** to separate those steps:

1. An outer fold holds out the next period, using Section 8's boundaries.
2. Three inner folds within its fitting period choose alpha for each feature set.
3. I refit on the outer fitting rows and predict the outer held-out block.
4. I combine the five outer blocks for the comparison.

Both levels check that fitting labels have arrived by the next block's first issue evening. Neither July–December validation nor 2026 is used in this ablation. For feature set $S$, with inner-selected $\widehat\alpha_{f,S}$:

$$\mathrm{MAE}_{S}=\frac1{745}\sum_{f=1}^{5}\sum_{i\in V_f}
\left|y_i-\widehat y_{i,S}^{\,(f,\widehat\alpha_{f,S})}\right|.$$

Baselines use those same 745 targets and each outer fold's fitting information. Nesting protects the alpha choice within each scored fit. If I then select whichever feature set has the smallest outer score, that further selection can still be optimistic. These are development comparisons.
""")

code(r"""
c1_dictionary = builder.feature_dictionary.loc[X_train.columns]
c1_domains = c1_dictionary["domain"]
c1_feature_sets = {
    "History + calendar": c1_domains.index[c1_domains.isin(["history", "calendar"])].tolist(),
    "Lifestyle + calendar": c1_domains.index[c1_domains.ne("history")].tolist(),
    "Full": X_train.columns.tolist(),
    "Full minus sleep": c1_domains.index[c1_domains.ne("sleep")].tolist(),
    "Full minus exercise": c1_domains.index[c1_domains.ne("exercise")].tolist(),
    "Full minus socializing": c1_domains.index[c1_domains.ne("socializing")].tolist(),
}
for name, columns in c1_feature_sets.items():
    assert "target_is_weekend" in columns
for domain in ["sleep", "exercise", "socializing"]:
    assert not c1_dictionary.loc[c1_feature_sets[f"Full minus {domain}"], "domain"].eq(domain).any()
display(pd.DataFrame({"Features": {name: len(columns) for name, columns in c1_feature_sets.items()},
                      "Columns": {name: ", ".join(columns) for name, columns in c1_feature_sets.items()}}))

c1_target_index = pd.DatetimeIndex(target_dates.loc[X_train.index], name="target_date")
c1_X = X_train.copy()
c1_X.index = c1_target_index
c1_y = pd.Series(y_train.to_numpy(), index=c1_target_index, name="Observed")
c1_outer_folds = available_date_splits(c1_target_index, horizon=1)
c1_oof = pd.DataFrame(np.nan, index=c1_target_index, columns=list(c1_feature_sets))
c1_baseline_oof = pd.DataFrame(np.nan, index=c1_target_index, columns=list(validation_baselines))
c1_choices = []
for fold_number, (fit, score) in enumerate(c1_outer_folds, 1):
    fit_dates, score_dates = c1_target_index[fit], c1_target_index[score]
    inner_folds = available_date_splits(fit_dates, horizon=1, n_splits=3)
    c1_baseline_oof.loc[score_dates] = horizon_baselines(c1_y.iloc[fit], score_dates, horizon=1)
    for name, columns in c1_feature_sets.items():
        choice = tune_development_ridge(c1_X.iloc[fit][columns], c1_y.iloc[fit], inner_folds)
        model = make_experiment_pipeline(choice["alpha"], len(fit)).fit(c1_X.iloc[fit][columns], c1_y.iloc[fit])
        prediction = model.predict(c1_X.iloc[score][columns])
        c1_oof.loc[score_dates, name] = prediction
        c1_choices.append({"Fold": fold_number, "Feature set": name, "Fit rows": len(fit),
                           "Validation rows": len(score), "alpha": choice["alpha"],
                           "Inner selected MAE": choice["mae"],
                           "Outer MAE": mean_absolute_error(c1_y.iloc[score], prediction)})
    print(f"Nested feature-ablation fold {fold_number}/5 complete ({len(fit)} fitting, {len(score)} held-out forecasts).", flush=True)

c1_common_dates = c1_oof.index[c1_oof.notna().all(axis=1)]
assert c1_common_dates.equals(pd.DatetimeIndex(target_dates.loc[common_cv_dates], name="target_date"))
assert len(c1_common_dates) == 745
c1_all_predictions = c1_baseline_oof.loc[c1_common_dates].join(c1_oof.loc[c1_common_dates])
c1_evaluator = ModelEvaluator(c1_y.loc[c1_common_dates], c1_all_predictions,
                              c1_baseline_oof.loc[c1_common_dates, "Persistence"])
c1_scores = c1_evaluator.metrics()
display(c1_scores.round(4))
c1_alpha_choices = pd.DataFrame(c1_choices).pivot(index="Fold", columns="Feature set", values="alpha")
display(c1_alpha_choices)
print("The outer scores evaluate the inner tuning procedure, not the minimum inner-CV errors.")
""")

md(r"""
### 12.3 Compare the errors on each date

On each target date, the full and reduced procedures face the same outcome. I compare their absolute errors directly:

$$d_i^{(S)}=|y_i-\widehat y_{i,S}|-|y_i-\widehat y_{i,\mathrm{full}}|,
\qquad \overline d^{(S)}=\mathrm{MAE}_{S}-\mathrm{MAE}_{\mathrm{full}}.$$

Positive means removing the inputs increased MAE, so the full model did better. Negative means the reduced model did better. The history comparison removes all lifestyle inputs; the other removals ask about one domain given the rest, with each procedure retuned. I also count dates on which the full model has the smaller miss. That percentage is descriptive: winning by a little on many days can be outweighed by a few larger losses. The dependent daily errors do not support an independent-day significance calculation.
""")

code(r"""
c1_actual = c1_y.loc[c1_common_dates]
c1_absolute_errors = c1_oof.loc[c1_common_dates].sub(c1_actual, axis=0).abs()
c1_paired = pd.DataFrame({
    "MAE reduced minus full": c1_absolute_errors.mean() - c1_absolute_errors["Full"].mean(),
    "Dates full has smaller absolute error (%)": c1_absolute_errors.gt(c1_absolute_errors["Full"], axis=0).mean() * 100,
})
display(c1_paired.drop(index="Full").round(4))
np.testing.assert_allclose(c1_paired["MAE reduced minus full"],
                           c1_scores.loc[c1_oof.columns, "MAE"] - c1_scores.loc["Full", "MAE"])

fig, axes = plt.subplots(2, 1, figsize=(9, 7.0))
short_names = ["History +\ncalendar", "Lifestyle +\ncalendar", "Full", "Minus\nsleep", "Minus\nexercise", "Minus\nsocializing"]
values = c1_scores.loc[list(c1_feature_sets), "MAE"]
axes[0].bar(range(6), values, color=[BLUE if name != "Full" else ORANGE for name in c1_feature_sets], width=0.6)
for position, value in enumerate(values):
    axes[0].text(position, value + 0.025, f"{value:.3f}", ha="center", fontsize=10)
axes[0].axhline(c1_scores.loc["Persistence", "MAE"], color=INK_2, linestyle="--", label="Persistence")
axes[0].set_xticks(range(6), short_names)
axes[0].set_ylim(0, max(values.max(), c1_scores.loc["Persistence", "MAE"]) + 0.2)
axes[0].set_ylabel("Outer-CV MAE (points)")
axes[0].set_title("Tuned feature sets on the same 745 training-period forecasts", pad=14)
axes[0].legend(fontsize=9)
removals = ["History + calendar", "Full minus sleep", "Full minus exercise", "Full minus socializing"]
gains = c1_paired.loc[removals, "MAE reduced minus full"]
axes[1].bar(range(4), gains, color=[BLUE if gain > 0 else ORANGE for gain in gains], width=0.55)
for position, value in enumerate(gains):
    axes[1].annotate(f"{value:+.4f}", (position, value), xytext=(0, 6 if value >= 0 else -14),
                     textcoords="offset points", ha="center", fontsize=10)
axes[1].axhline(0, color=INK_2, linewidth=1)
axes[1].set_xticks(range(4), ["All lifestyle", "Sleep", "Exercise", "Socializing"])
axes[1].set_ylabel("MAE without domain − full MAE")
axes[1].set_title("Positive: including the domain helps the full model", pad=12)
axes[1].margins(y=0.35)
for ax in axes:
    ax.grid(axis="x", visible=False)
fig.tight_layout(h_pad=2.5)
plt.show()
""")
interp("c1_results")

md(r"""
### 12.4 What an ablation can and cannot answer

The ablation measures additional forecasting value for these inputs and this procedure. It cannot tell me whether a habit causally helps my wellbeing. Information could be delayed, nonlinear, measured poorly or already reflected in current anxiety. After a domain is removed, the other coefficients can compensate. That is why a small removal difference does not prove the domain contains no information. The nested comparison is still more relevant to my forecasting question than ranking individual coefficient signs. The next section repeats the habit comparison with a forest. I then evaluate the selected procedures on 2026, while retaining the disclosure that I explored that year earlier.
""")

# ---------------------------------------------------------------------------
# 13. Random forests, from sklearn and from scratch
# ---------------------------------------------------------------------------
md(r"""
<a id="section-13"></a>

## 13. Can a random forest capture what ridge misses?

Ridge has one additive slope per input. A tree can ask a question conditionally: does a sleep threshold matter differently when current anxiety is high, or when there was no socializing? That could capture a useful pattern or fit a coincidence. I judge it by the later-date forecasts. A tree partitions the input space and assigns a constant prediction to each region. A forest averages many such partitions. It can express thresholds and interactions without explicit product features, but that ability does not show that a particular interaction exists in my journal.

I keep **$k=7,h=1$** for both families. The roughly 0.003-point window difference in Section 11 gives little reason to change the reference before the family comparison.

### 13.1 How a regression tree makes a prediction

A leaf gives its observations one shared prediction. If that number is $c$, its cost is $\sum_{i\in S}(y_i-c)^2$. Differentiating gives $2|S|c-2\sum_{i\in S}y_i=0$, so the best constant is the target mean $\overline y_S$. For feature $j$ and threshold $q$, the children are $S_L=\{i:x_{ij}\leq q\}$ and $S_R=\{i:x_{ij}>q\}$. The split helps if their separate means reduce squared error compared with one parent mean. Using target variance with divisor $|S|$, that reduction is

$$\Delta=\mathrm{Var}(S)-\frac{|S_L|}{|S|}\mathrm{Var}(S_L)-\frac{|S_R|}{|S|}\mathrm{Var}(S_R).$$

The child variances are weighted by their sample fractions, so a tiny child does not count as much as a large one. Multiplying by the parent size gives the equivalent SSE reduction: $$|S|\Delta=\mathrm{SSE}(S)-\mathrm{SSE}(S_L)-\mathrm{SSE}(S_R).$$
These are variances of the **targets**, not of the feature being split. I search for the largest positive gain allowed by the depth and leaf-size rules.

#### A split I can calculate by hand

The later test uses $x=[0,1,2,3,4,5,6,7]$ and $y=[0,0,1,1,6,6,8,8]$. These are arithmetic examples. The shared prediction is **3.75**, SSE **89.5**, and variance **11.1875**. At threshold **3.5**, the left targets are $[0,0,1,1]$ and the right targets $[6,6,8,8]$. Their means are **0.5 and 7**, with variances **0.25 and 1**:

$$\Delta=11.1875-\frac48(0.25)-\frac48(1)=10.5625.$$

The child SSE is $4(0.25)+4(1)=5$, so the reduction is $84.5=8\Delta$. A further split separates the distinct levels within each child. With real ratings, more splitting may instead isolate noise; depth and minimum support limit that. This search is greedy. It chooses the best split at the current node and repeats within its children, rather than searching all complete trees for a global optimum. A new row follows stored decisions to a leaf and receives its fitting-target mean. Its future outcome is never used during that prediction.

A forest makes trees differ by drawing bootstrap samples and sampling candidate features at each node. It then predicts

$$\widehat y(x)=\frac1T\sum_{b=1}^{T}h_b(x).$$

Each bootstrap has $n$ draws with replacement, so some fitting days repeat and others are absent. New feature subsets help trees make different partitions instead of always following the same strongest input.

#### Why several trees can be more stable than one

To see why averaging can help, imagine repeating the learning experiment with new training data and tree randomization. If tree predictions have common variance $v$ and pairwise correlation $\rho$, then

$$\mathrm{Var}\!\left(\frac1T\sum_b h_b(x)\right)
=\frac{v}{T}+\frac{T-1}{T}\rho v
=v\left[\rho+\frac{1-\rho}{T}\right].$$

Increasing tree count reduces the unshared part of the variability, while a correlated component remains. Diversity matters as well as the number of trees. This calculation concerns tree predictions, not independent journal days or an estimated interval for my forecasts. Trees and their average predict within the range of fitting targets. That suits a bounded scale but limits extrapolation to severe values absent from fitting. Ridge has no such constraint. Neither property guarantees the better forecast. The forest has no built-in understanding of dates. Its history comes from the features in Section 6. Its row bootstrap is part of learning, not an argument that time dependence can be ignored. Chronological evaluation is still needed. Coefficient uncertainty later uses a different, calendar-block bootstrap.

### 13.2 Tune on training, then ablate on validation

I compare six specified depth/leaf/feature-sampling configurations, each with 60 squared-error trees. Each feature set gets its own training-only five-fold search, followed by refitting on 899 rows and scoring the same 184 validation targets.

| Setting | Role in the learning procedure |
|---|---|
| `max_depth` | Limits the number of decisions on a path; depth 3 permits at most 8 leaves |
| `min_samples_leaf` | Requires support for each leaf, avoiding predictions based on a few distinct fitting rows |
| `max_features` | Controls the candidate feature subset at a node; `sqrt` uses $\lfloor\sqrt d\rfloor$, while 0.8 uses $\lfloor0.8d\rfloor$ |
| `n_estimators=60` | Fixes the number of trees being averaged across all candidates |
| `bootstrap=True` | Gives each tree a with-replacement fitting sample |
| `random_state=156` | Makes the experiment reproducible; it is not a claim that randomness has been eliminated |

This is a limited search, not every combination of the settings. Some change together, so a winning configuration cannot isolate the contribution of one setting. For configuration $\theta$ and feature set $S$, selection uses

$$\widehat\theta_S=\operatorname*{arg\,min}_{\theta\in\Theta}
\frac1{745}\sum_{f=1}^{5}\sum_{i\in V_f}|y_i-\widehat f_{f,S,\theta}(x_i)|,$$

The tree splits minimize squared-error impurity; configuration selection uses MAE. All candidates use the same 745 internal targets. Each fold refits its imputer, and each feature set is adapted separately. The groups match Section 12, with calendar shared and related companions removed together. Trees do not need standardization for a monotone unit change: ordering stays the same and thresholds change units. Missing-value imputation still belongs inside fitting.
This forest ablation is scored on July–December validation. Section 12's ridge ablation used nested training CV. I compare rankings within their own tables, not their raw errors as though they covered the same dates. Choosing the best forest feature set from validation also makes its winning score optimistic; the later period provides another check.
""")

code(r"""
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

FOREST_TREES = 60
FOREST_CONFIGS = [
    {"max_depth": depth, "min_samples_leaf": leaf, "max_features": features}
    for depth, leaf, features in [(3, 8, "sqrt"), (6, 8, "sqrt"), (None, 8, "sqrt"),
                                   (3, 20, 0.8), (6, 20, 0.8), (None, 20, 0.8)]
]


def make_forest_pipeline(config, oob=False):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("forest", RandomForestRegressor(n_estimators=FOREST_TREES, criterion="squared_error",
                                           bootstrap=True, oob_score=oob, random_state=156,
                                           n_jobs=1, **config)),
    ])


forest_search_rows, forest_validation_rows = [], []
forest_validation_predictions, forest_training_models, forest_selected_configs = {}, {}, {}
for name, columns in c1_feature_sets.items():
    candidate_scores = []
    for candidate_number, config in enumerate(FOREST_CONFIGS):
        oof = pd.Series(np.nan, index=X_train.index)
        for fit, score in cv_splits["Expanding TimeSeriesSplit"]:
            assert target_dates.loc[X_train.index[fit]].max() <= X_train.index[score].min()
            model = make_forest_pipeline(config)
            model.fit(X_train.iloc[fit][columns], y_train.iloc[fit])
            oof.iloc[score] = model.predict(X_train.iloc[score][columns])
        mae = mean_absolute_error(y_train.loc[common_cv_dates], oof.loc[common_cv_dates])
        candidate_scores.append(mae)
        forest_search_rows.append({"Feature set": name, "Candidate": candidate_number,
                                   "Candidate CV MAE": mae, **config})
    best_number = int(np.argmin(candidate_scores))
    config = FOREST_CONFIGS[best_number].copy()
    fitted = make_forest_pipeline(config, oob=True).fit(X_train[columns], y_train)
    prediction = pd.Series(fitted.predict(X_val[columns]), index=X_val.index)
    forest_validation_predictions[name] = prediction
    forest_training_models[name], forest_selected_configs[name] = fitted, config
    forest_validation_rows.append({"Feature set": name, "Features": len(columns),
                                    "Chosen candidate": best_number, "Training CV MAE": candidate_scores[best_number],
                                    **regression_scores(y_val, prediction, validation_baselines["Persistence"])})
    print(f"Forest tuning and validation complete: {name}", flush=True)

forest_validation_scores = pd.DataFrame(forest_validation_rows).set_index("Feature set")
forest_tuning_details = pd.DataFrame(forest_search_rows)
display(forest_validation_scores.round(4))
forest_feature_choice = forest_validation_scores["MAE"].idxmin()
forest_config_choice = forest_selected_configs[forest_feature_choice]
forest_columns_choice = c1_feature_sets[forest_feature_choice]
print("Validation-selected forest feature set:", forest_feature_choice)
print("Selected configuration:", forest_config_choice)
print("The CV minima are selection scores; the validation columns refer to July–December 2025.")
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 4.6))
values = forest_validation_scores["MAE"]
ax.bar(range(len(values)), values, color=[ORANGE if name == forest_feature_choice else BLUE for name in values.index])
for position, value in enumerate(values):
    ax.text(position, value - 0.07, f"{value:.3f}", ha="center", va="top", fontsize=10, color="white", weight="bold")
ax.axhline(validation_baseline_scores.loc["Persistence", "MAE"], color=INK_2, linestyle="--", label="Persistence")
ax.set_xticks(range(6), ["History +\ncalendar", "Lifestyle +\ncalendar", "Full", "Minus\nsleep", "Minus\nexercise", "Minus\nsocializing"])
ax.set_ylim(0, max(values.max(), validation_baseline_scores.loc["Persistence", "MAE"]) + 0.2)
ax.set_ylabel("Validation MAE (anxiety points)")
ax.set_title("Forest ablation: separately tuned models, same 184 validation targets", pad=14)
ax.grid(axis="x", visible=False)
ax.legend()
fig.tight_layout()
plt.show()
""")
interp("forest_ablation")

md(r"""
### 13.3 Out-of-bag scoring is a diagnostic, not temporal validation

One bootstrap draw misses a given row with probability $1-1/n$. All $n$ draws miss it with probability $(1-1/n)^n\approx e^{-1}\approx36.8\%$. Each row can therefore be predicted using the trees that left it out:

$$\widehat y_i^{\mathrm{OOB}}=\frac1{|\mathcal B_i|}\sum_{b\in\mathcal B_i}h_b(x_i).$$

The eligible tree set $\mathcal B_i$ differs by row. If it is empty, the scratch implementation stores `NaN` and leaves the row out of OOB $R^2$. I report coverage as well as score and calculate it from actual bootstrap membership. OOB leaves a row out of a tree's fitting targets, but the pipeline's imputer was fitted on the training inputs as a whole. It is not a fully held-out pipeline evaluation. More importantly for this project, exclusion is random in time: an early OOB row can be predicted by a tree fitted to later days. I keep OOB as an internal diagnostic, not a substitute for chronological forecasts. Its $R^2$ also uses a different scale from MAE.

### 13.4 Build the tree and forest from scratch

For each candidate feature I sort the values and try thresholds between distinct neighbors. Cumulative target sums let me calculate child costs using $\mathrm{SSE}=\sum y_i^2-(\sum y_i)^2/n$, without rebuilding every child array at every threshold. A forest bootstrap is stored as included rows with draw-count weights $w_i$. The weighted mean is $\sum_iw_iy_i/\sum_iw_i$, and weighted SSE is $\sum_iw_iy_i^2-(\sum_iw_iy_i)^2/\sum_iw_i$. Repeated draws affect those calculations. Minimum leaf size counts distinct included rows, matching the reference's weighted-bootstrap behavior.
Each tree owns one random-number generator. Recursive nodes draw fresh feature subsets from it; reseeding by depth would make nodes at the same depth share feature choices. If the initial subset offers no valid partition, the code checks additional features, including around constant indicators. A valid split must meet leaf support and improve impurity.

#### Following the implementation

`_grow` stores the weighted mean first, so a node already has a prediction if it stops. Otherwise it sorts candidate features, checks distinct values and leaf sizes, calculates the combined child SSE and keeps the best positive gain. It stores that decision and recurses on the two children.

Prediction follows the saved decisions and returns a leaf mean. The forest averages the separate tree predictions. Its stored bootstrap draws also make OOB membership auditable:

| Scratch object | What it stores or computes |
|---|---|
| `root_` and child dictionaries | The learned decisions and leaf means |
| `multiplicity` | How many times each original fitting row was drawn for one tree |
| `trees_` | The separately fitted randomized trees |
| `bootstrap_indices_` | The draws needed to audit which rows were excluded |
| `oob_counts_` | The number of eligible OOB trees for each fitting row |
| `oob_prediction_` | The mean prediction from those eligible trees only |
| Forest `predict` | One column of predictions per tree, averaged across columns |

I check a deterministic one-feature tree against sklearn, then weighted inputs, repeated-seed forests, explicit tree averaging and reconstructed OOB predictions. Similar validation MAE alone would not check those pieces.
""")

code(r"""
class RegressionTreeScratch:
    def __init__(self, max_depth=None, min_samples_leaf=8, max_features="sqrt", random_state=156):
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.max_features, self.random_state = max_features, random_state

    def fit(self, X, y, sample_weight=None):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or len(y) == 0:
            raise ValueError("Expected nonempty X (n,d) and y (n,)")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Impute inputs before fitting")
        weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights.shape != y.shape or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Supply positive finite weights for the included rows")
        self.n_features_in_ = X.shape[1]
        self.rng_ = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, y, weights, 0)
        return self

    def _grow(self, X, y, weights, depth):
        node = {"value": float(np.average(y, weights=weights))}
        n, d = X.shape
        if (self.max_depth is not None and depth >= self.max_depth) or n < 2 * self.min_samples_leaf:
            return node
        total_weight = float(weights.sum())
        parent_sse = float(np.sum(weights * (y - node["value"]) ** 2))
        if parent_sse <= 1e-12:
            return node
        count = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else max(1, int(float(self.max_features) * d))
        best_gain, best_split = 0., None
        valid_partition = False
        for inspected, feature in enumerate(self.rng_.permutation(d)):
            if inspected >= min(d, count) and valid_partition:
                break
            order = np.argsort(X[:, feature], kind="stable")
            xs, ys, ws = X[order, feature], y[order], weights[order]
            positions = np.arange(self.min_samples_leaf, n - self.min_samples_leaf + 1)
            positions = positions[xs[positions - 1] < xs[positions]]
            if not len(positions):
                continue
            valid_partition = True
            sums, squares, cumulative_weight = np.cumsum(ws * ys), np.cumsum(ws * ys ** 2), np.cumsum(ws)
            left_sum, left_sq = sums[positions - 1], squares[positions - 1]
            right_sum, right_sq = sums[-1] - left_sum, squares[-1] - left_sq
            left_weight = cumulative_weight[positions - 1]
            children_sse = left_sq - left_sum ** 2 / left_weight + right_sq - right_sum ** 2 / (total_weight - left_weight)
            gains = (parent_sse - children_sse) / total_weight
            best_position = int(np.argmax(gains))
            if gains[best_position] > best_gain + 1e-12:
                split_at = positions[best_position]
                best_gain = float(gains[best_position])
                best_split = (int(feature), float(xs[split_at - 1] + (xs[split_at] - xs[split_at - 1]) / 2))
        if best_split is None:
            return node
        feature, threshold = best_split
        left = X[:, feature] <= threshold
        node.update({"feature": feature, "threshold": threshold,
                     "left": self._grow(X[left], y[left], weights[left], depth + 1),
                     "right": self._grow(X[~left], y[~left], weights[~left], depth + 1)})
        return node

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError("Prediction inputs must be finite with the fitted columns")
        predictions = []
        for row in X:
            node = self.root_
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            predictions.append(node["value"])
        return np.array(predictions)


class RandomForestRegressorScratch:
    def __init__(self, n_estimators=60, max_depth=None, min_samples_leaf=8, max_features="sqrt", random_state=156):
        self.n_estimators, self.random_state = n_estimators, random_state
        self.tree_options = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.random_state)
        self.trees_, self.bootstrap_indices_ = [], []
        oob_sum, self.oob_counts_ = np.zeros(len(y)), np.zeros(len(y), dtype=int)
        for _ in range(self.n_estimators):
            sampled = rng.integers(0, len(y), size=len(y))
            tree = RegressionTreeScratch(random_state=int(rng.integers(0, 2 ** 31 - 1)), **self.tree_options)
            multiplicity = np.bincount(sampled, minlength=len(y))
            included = multiplicity > 0
            tree.fit(X[included], y[included], sample_weight=multiplicity[included])
            self.trees_.append(tree)
            self.bootstrap_indices_.append(sampled)
            oob = np.setdiff1d(np.arange(len(y)), np.unique(sampled))
            oob_sum[oob] += tree.predict(X[oob])
            self.oob_counts_[oob] += 1
        covered = self.oob_counts_ > 0
        self.oob_prediction_ = np.full(len(y), np.nan)
        self.oob_prediction_[covered] = oob_sum[covered] / self.oob_counts_[covered]
        self.oob_score_ = r2_score(y[covered], self.oob_prediction_[covered]) if covered.sum() > 1 else np.nan
        return self

    def predict(self, X):
        return np.column_stack([tree.predict(X) for tree in self.trees_]).mean(axis=1)
""")

code(r"""
# Unique optimum on a one-feature example: exact agreement is appropriate here.
tree_check_X = np.arange(8, dtype=float).reshape(-1, 1)
tree_check_y = np.array([0., 0., 1., 1., 6., 6., 8., 8.])
tree_check = RegressionTreeScratch(max_depth=2, min_samples_leaf=2, max_features=1.).fit(tree_check_X, tree_check_y)
tree_reference = DecisionTreeRegressor(max_depth=2, min_samples_leaf=2, max_features=1., random_state=156).fit(tree_check_X, tree_check_y)
np.testing.assert_allclose(tree_check.predict(tree_check_X), tree_reference.predict(tree_check_X))
assert tree_check.root_["threshold"] == tree_reference.tree_.threshold[0]
check_weights = np.array([1., 2., 1., 3., 1., 1., 2., 1.])
weighted_check = RegressionTreeScratch(max_depth=1, min_samples_leaf=2, max_features=1.).fit(
    tree_check_X, tree_check_y, sample_weight=check_weights)
weighted_reference = DecisionTreeRegressor(max_depth=1, min_samples_leaf=2, random_state=156).fit(
    tree_check_X, tree_check_y, sample_weight=check_weights)
np.testing.assert_allclose(weighted_check.predict(tree_check_X), weighted_reference.predict(tree_check_X))
seed_check_a = RandomForestRegressorScratch(n_estimators=5, max_depth=2, min_samples_leaf=2).fit(tree_check_X, tree_check_y)
seed_check_b = RandomForestRegressorScratch(n_estimators=5, max_depth=2, min_samples_leaf=2).fit(tree_check_X, tree_check_y)
np.testing.assert_allclose(seed_check_a.predict(tree_check_X), seed_check_b.predict(tree_check_X))
np.testing.assert_allclose(seed_check_a.predict(tree_check_X),
                           np.mean([tree.predict(tree_check_X) for tree in seed_check_a.trees_], axis=0))
for row, count in enumerate(seed_check_a.oob_counts_):
    eligible_trees = [tree for tree, sampled in zip(seed_check_a.trees_, seed_check_a.bootstrap_indices_) if row not in sampled]
    assert count == len(eligible_trees)
    if count:
        np.testing.assert_allclose(seed_check_a.oob_prediction_[row],
                                   np.mean([tree.predict(tree_check_X[[row]])[0] for tree in eligible_trees]))
print("Passed: deterministic split, sklearn tree agreement, seed reproducibility, forest averaging and OOB membership.")

selected_forest_training = forest_training_models[forest_feature_choice]
forest_imputer = MedianStandardizerScratch(scale=False).fit(X_train[forest_columns_choice])
np.testing.assert_allclose(forest_imputer.transform(X_train[forest_columns_choice]),
    selected_forest_training.named_steps["imputer"].transform(X_train[forest_columns_choice]))
forest_train_matrix = forest_imputer.transform(X_train[forest_columns_choice])
forest_val_matrix = forest_imputer.transform(X_val[forest_columns_choice])
scratch_forest = RandomForestRegressorScratch(n_estimators=FOREST_TREES, **forest_config_choice).fit(forest_train_matrix, y_train)
scratch_forest_validation = pd.Series(scratch_forest.predict(forest_val_matrix), index=X_val.index)
assert scratch_forest_validation.between(y_train.min(), y_train.max()).all()
forest_implementation_scores = pd.DataFrame({
    "sklearn forest": regression_scores(y_val, forest_validation_predictions[forest_feature_choice], validation_baselines["Persistence"]),
    "Scratch forest": regression_scores(y_val, scratch_forest_validation, validation_baselines["Persistence"]),
}).T
display(forest_implementation_scores.round(4))
sklearn_oob_counts = np.zeros(len(y_train), dtype=int)
for sampled in selected_forest_training.named_steps["forest"].estimators_samples_:
    excluded = np.bincount(sampled, minlength=len(y_train)) == 0
    sklearn_oob_counts += excluded
assert (sklearn_oob_counts > 0).all()
display(pd.DataFrame({"OOB R2": [selected_forest_training.named_steps["forest"].oob_score_, scratch_forest.oob_score_],
                      "Covered fitting rows": [int((sklearn_oob_counts > 0).sum()), int((scratch_forest.oob_counts_ > 0).sum())]},
                     index=["sklearn forest", "Scratch forest"]).round(4))
""")
interp("forest_scratch")

md(r"""
### 13.5 Fix the procedures before the final evaluation

The deterministic tree can match a library split exactly. Entire forests use different bootstrap and feature-sampling streams, with possible differences in threshold arithmetic. I check their mechanics and compare their validation behavior rather than expect ensemble equality. The scratch forest stays an implementation comparison. For ridge I compare full and history-plus-calendar forecasts on the same 2025 block. Full retains Section 9's positive-alpha search; history uses Section 11's extended grid including OLS. These are the documented procedures being compared. Section 12 remains the controlled ridge ablation with a common search grid.

I now fix inputs, window, horizon, penalties or forest settings, and the warning-cutoff selection rule. I can still refit those procedures on all pre-2026 development rows. Freezing choices does not mean keeping the original 899-row coefficients forever. It means I will not change the procedure after seeing its 2026 score and then describe that score as an independent test.
""")

code(r"""
ridge_development_models = {"Full": ridge_pipeline}
ridge_development_predictions = {"Full": ridge_validation_predictions}
history_columns = c1_feature_sets["History + calendar"]
history_choice = tune_development_ridge(X_train[history_columns], y_train, cv_splits["Expanding TimeSeriesSplit"])
history_model = make_experiment_pipeline(history_choice["alpha"], len(X_train)).fit(X_train[history_columns], y_train)
ridge_development_models["History + calendar"] = history_model
ridge_development_predictions["History + calendar"] = pd.Series(history_model.predict(X_val[history_columns]), index=X_val.index)
ridge_development_scores = pd.DataFrame({
    name: regression_scores(y_val, prediction, validation_baselines["Persistence"])
    for name, prediction in ridge_development_predictions.items()}).T
display(ridge_development_scores.round(4))
ridge_feature_choice = ridge_development_scores["MAE"].idxmin()
ridge_columns_choice = c1_feature_sets[ridge_feature_choice]
ridge_alpha_choice = selected_alpha if ridge_feature_choice == "Full" else history_choice["alpha"]
print("Validation-selected ridge inputs:", ridge_feature_choice, "; alpha:", ridge_alpha_choice)
""")

# ---------------------------------------------------------------------------
# 14. Frozen-model final evaluation
# ---------------------------------------------------------------------------
md(r"""
<a id="section-14"></a>

## 14. Head-to-head on the 2026 final period

The development choices are fixed. I refit on targets through **31 December 2025** and forecast the observed 2026 targets. Both model families keep their selected inputs, settings and seven-day window, and all forecasts follow the same evening-to-next-evening timing. This is the first model-scoring use of 2026 in the notebook. I did not fit models on that year, but I explored it while designing the analysis, so it is not a completely unseen test. New data collected after these choices were fixed would give a more independent check. Rerunning this notebook reproduces the chosen evaluation, not a new untouched test each time. I look at average error, misses on severe days and advance warnings separately. The days I most want to anticipate may still be the ones the model predicts poorly.

| Data role | Targets | What happens here |
|---|---:|---|
| Original training | 899 | Previously fitted CV models and learned development settings |
| 2025 validation | 184 | Compared feature sets and selected warning cutoffs |
| Combined development | 1,083 | Refits the already selected forecasting procedures |
| 2026 final evaluation | 282 observed targets | Measures fixed-procedure errors and warnings |

Final outcomes calculate the errors and can become history for later forecasts. They do not fit medians, scales, weights, trees or cutoffs. That policy matches successive forecasts, not predicting the whole year from January without further observations.

### 14.1 Fix the high-anxiety warning rule using validation

I keep the definition of a high day at **rating 6 or above**. A warning uses a different threshold: the numeric forecast must be at least a cutoff selected on **2025 validation**. The cutoff can be below 6 because the regressors tend to predict less extreme ratings. Their scores are rating forecasts, not probabilities. For each main rule I maximize validation $F_1=2PR/(P+R)$, choosing the highest cutoff in a tie. This balances precision and recall in a stated way, but does not encode my personal costs for false alarms and misses. The selected validation warning score benefits from the cutoff search.

#### Turn a rating forecast into a warning

Let $z_i=\mathbb1\{y_i\geq6\}$, score $s_i=\widehat y_i$ and warning $A_i(q)=\mathbb1\{s_i\geq q\}$. Six defines the observed event; $q$ defines the forecast decision. For example, predicting 4.8 for an eventual rating of 7 misses severity by 2.2 points, but still gives a correct warning at a cutoff of 4.4. Lowering the cutoff can catch more high days and also warn on more moderate ones.

The counts are

$$\mathrm{TP}=\sum_i A_i z_i,\qquad
\mathrm{FP}=\sum_i A_i(1-z_i),\qquad
\mathrm{FN}=\sum_i(1-A_i)z_i.$$

Precision is $P=\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$ and recall is $R=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$, giving

$$F_1=\frac{2\mathrm{TP}}{2\mathrm{TP}+\mathrm{FP}+\mathrm{FN}},\qquad
q^*=\operatorname*{arg\,max}_{q\in\mathcal Q_{\mathrm{val}}}F_{1,\mathrm{val}}(q).$$

The curve code takes unique score cutoffs and counts warnings directly; a tied-score example checks it against sklearn. The last curve endpoint has no numeric cutoff, so I exclude it when selecting $q^*$. Among tied F1 values, the highest cutoff gives the stricter rule. F1 leaves out true negatives. I show counts, precision and recall as well, because no one number describes the whole tradeoff. Precision 0.56 means 56% of warning days were high in the evaluated sample; it is not a calibrated probability attached to each forecast.
""")

code(r"""
from sklearn.metrics import precision_recall_curve as sklearn_precision_recall_curve

def precision_recall_curve(actual_high, scores):
    actual_high, scores = np.asarray(actual_high,dtype=bool), np.asarray(scores,dtype=float)
    if actual_high.ndim!=1 or actual_high.shape!=scores.shape or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Need aligned, finite binary outcomes and scores")
    positives = int(actual_high.sum())
    if not positives:
        raise ValueError("This warning analysis needs at least one high target")
    thresholds = np.unique(scores)
    precision, recall = [], []
    for cutoff in thresholds:
        warning = scores>=cutoff
        tp = int((warning & actual_high).sum())
        precision.append(tp/int(warning.sum()))
        recall.append(tp/positives)
    # The final plot endpoint has no corresponding decision threshold.
    return np.r_[precision,1.], np.r_[recall,0.], thresholds

pr_example = ([False,True,True,False], [0.2,0.7,0.7,0.9])
for custom,reference in zip(precision_recall_curve(*pr_example),sklearn_precision_recall_curve(*pr_example)):
    np.testing.assert_allclose(custom,reference)


warning_validation_predictions = {
    "Persistence": validation_baselines["Persistence"],
    "Ridge": ridge_development_predictions[ridge_feature_choice],
    "Random forest": forest_validation_predictions[forest_feature_choice],
}
warning_cutoffs, cutoff_rows = {}, []
validation_high = y_val.to_numpy() >= 6
for name, scores in warning_validation_predictions.items():
    precision, recall, cutoffs = precision_recall_curve(validation_high, scores)
    f1 = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                   out=np.zeros(len(cutoffs)), where=precision[:-1] + recall[:-1] > 0)
    tied = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    chosen = tied[-1]
    warning_cutoffs[name] = float(cutoffs[chosen])
    cutoff_rows.append({"Model": name, "Frozen cutoff": cutoffs[chosen], "Validation precision": precision[chosen],
                        "Validation recall": recall[chosen], "Validation F1 (selected)": f1[chosen]})
display(pd.DataFrame(cutoff_rows).set_index("Model").round(4))
frozen_model_choices = {
    "lookback": 7, "horizon": 1,
    "ridge_features": ridge_feature_choice, "ridge_alpha_mean_error": float(ridge_alpha_choice),
    "forest_features": forest_feature_choice, "forest_trees": FOREST_TREES,
    "forest_config": forest_config_choice.copy(), "warning_cutoffs": warning_cutoffs.copy(),
}
print("Frozen development choices:", frozen_model_choices)
""")

md(r"""
### 14.2 Refit once, then cache every final prediction

On the first final issue evening, **31 December**, that day's development target is already known. The refit can use it before predicting 1 January. It then receives each new evening's inputs without changing parameters during 2026. The selected ridge penalty remains about **0.0316228** in our mean-error convention. Sklearn alpha changes from $899\alpha\approx28.4289$ to $1083\alpha\approx34.2475$ only because the fitting count changes. Medians, scales and coefficients are re-estimated on those 1,083 development examples. The forests similarly fit fresh trees using their fixed settings.

The mean baseline is recomputed from development targets. Persistence and the weekly mean retain their fallbacks. I include both forest implementations with the same configuration and inputs. Warning cutoffs transfer from the 899-row validation fits to the development refits. Refit scores may have a different distribution, so validation precision and F1 may not carry over. Testing that transfer is part of this fixed procedure; I do not adjust cutoffs on 2026. Every plot and warning table below uses the cached predictions. All procedures have the same target-date index and exclude the same **two unrecorded final ratings**. Missing inputs use fitted preprocessing or baseline fallbacks.

#### Read the scorecard in the units of the question

For the $m=282$ observed targets, MAE is $m^{-1}\sum_i|y_i-\widehat y_i|$ and RMSE is $\sqrt{m^{-1}\sum_i(y_i-\widehat y_i)^2}$. Persistence skill is

$$1-\frac{\mathrm{MAE}_{\mathrm{model}}}{\mathrm{MAE}_{\mathrm{persistence}}}.$$

An average reduction does not mean each day improved. $R^2$ uses the evaluated outcomes' own mean as its squared-error reference; the training-mean baseline is an actual forecast learned earlier. Neither is classification accuracy.
""")

code(r"""
development_mask = target_dates <= VALIDATION_END
final_mask = target_dates > VALIDATION_END
X_development, y_development = X_features.loc[development_mask], y_next.loc[development_mask]
X_final, y_final = X_features.loc[final_mask], y_next.loc[final_mask]
assert target_dates.loc[X_development.index].max() <= X_final.index.min()
assert X_development.index.intersection(X_final.index).empty
assert y_development.notna().all() and y_final.notna().all()
final_target_index = pd.DatetimeIndex(target_dates.loc[X_final.index], name="target_date")

final_ridge_model = make_experiment_pipeline(ridge_alpha_choice, len(X_development)).fit(
    X_development[ridge_columns_choice], y_development)
final_forest_model = make_forest_pipeline(forest_config_choice).fit(X_development[forest_columns_choice], y_development)
final_forest_imputer = final_forest_model.named_steps["imputer"]
final_scratch_imputer = MedianStandardizerScratch(scale=False).fit(X_development[forest_columns_choice])
np.testing.assert_allclose(final_scratch_imputer.transform(X_development[forest_columns_choice]),
    final_forest_imputer.transform(X_development[forest_columns_choice]))
final_scratch_forest = RandomForestRegressorScratch(n_estimators=FOREST_TREES, **forest_config_choice).fit(
    final_scratch_imputer.transform(X_development[forest_columns_choice]), y_development)

final_predictions = baseline_predictions(y_development, X_final, clean["anxiety_level"])
final_predictions["Ridge"] = final_ridge_model.predict(X_final[ridge_columns_choice])
final_predictions["Random forest"] = final_forest_model.predict(X_final[forest_columns_choice])
final_predictions["Scratch forest"] = final_scratch_forest.predict(final_scratch_imputer.transform(X_final[forest_columns_choice]))
final_predictions.index = final_target_index
final_actual = pd.Series(y_final.to_numpy(), index=final_target_index, name="Observed")
final_evaluator = ModelEvaluator(final_actual, final_predictions, final_predictions["Persistence"])
final_scorecard = final_evaluator.metrics()
display(final_scorecard.round(4))
print(f"Refitted on {len(X_development):,} development targets; scored {len(final_actual)} final targets.")
print("Final target dates:", final_target_index.min().date(), "to", final_target_index.max().date())
print("Excluded final target ratings:", int(clean.loc[final_target_index.min():final_target_index.max(), "anxiety_level"].isna().sum()))
print("Raw final ridge predictions outside 0–10:", int(((final_predictions["Ridge"] < 0) | (final_predictions["Ridge"] > 10)).sum()))
""")
interp("final_scorecard")

code(r"""
final_calendar = pd.date_range(final_actual.index.min(), final_actual.index.max(), freq="D")
fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True, sharey=True)
for ax, name, color in zip(axes, ["Persistence", "Ridge", "Random forest"], [ORANGE, BLUE, "#16877d"]):
    ax.plot(final_calendar, final_actual.reindex(final_calendar), color=INK_2, linewidth=1, alpha=0.65, label="Observed")
    ax.plot(final_calendar, final_predictions[name].reindex(final_calendar), color=color, linewidth=1.5, label=name)
    ax.set_ylim(-0.4, 10.4)
    ax.set_ylabel("Anxiety")
    ax.set_title(name, fontsize=11, pad=8)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
axes[-1].set_xlim(final_calendar.min(), final_calendar.max())
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[-1].set_xlabel("Target date · gaps preserve missing target ratings")
fig.suptitle("2026 one-day-ahead forecasts with frozen model choices", fontsize=13, weight="bold")
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=1.5)
plt.show()

final_error_levels = pd.DataFrame({"n": final_actual.groupby(final_actual).size()})
for name in ["Ridge", "Random forest"]:
    table = final_evaluator.errors_by_level(name)
    final_error_levels[f"{name} MAE"] = table["MAE"]
    final_error_levels[f"{name} bias"] = table["Bias"]
display(final_error_levels.round(3))
fig, ax = plt.subplots(figsize=(8.5, 4.3))
levels = final_error_levels.index.to_numpy()
ax.bar(levels - 0.18, final_error_levels["Ridge bias"], width=0.35, color=BLUE, label="Ridge")
ax.bar(levels + 0.18, final_error_levels["Random forest bias"], width=0.35, color="#16877d", label="Random forest")
ax.axhline(0, color=INK_2, linewidth=1)
ax.set_xticks(levels, [f"{int(level)}\nn={int(final_error_levels.loc[level, 'n'])}" for level in levels])
ax.set_xlabel("Observed anxiety level and sample count")
ax.set_ylabel("Mean prediction − observation (points)")
ax.set_title("Do the models underpredict high-anxiety days in 2026?", pad=14)
ax.legend()
ax.grid(axis="x", visible=False)
fig.tight_layout()
plt.show()
""")
interp("final_error_patterns")

md(r"""
### 14.3 High-day warnings and episode recall

Day-level recall counts each high target. I also want to know whether warnings cover sustained stretches. I define an **episode** as at least two consecutive calendar days with observed ratings $\geq6$. Missing ratings break an observed run; they are not filled. I identify runs on the whole calendar before retaining those whose starts fall in the final period. That avoids calling a December continuation a new January episode. A run at the end of the file may be incomplete, so these are observed runs rather than a complete event history.

**Episode recall** asks whether there is at least one warning for a day anywhere in the run. **Observed-onset recall** asks whether a warning issued the preceding evening targets its first recorded high day. The second is stricter, but a start after a missing rating might actually be a continuation. I treat those starts cautiously.

#### Counting episodes and their starts

For qualifying runs $E_1,\ldots,E_K$ and their first dates $o_k$:

$$\mathrm{EpisodeRecall}=\frac1K\sum_{k=1}^K\mathbb 1\!\left\{\sum_{i\in E_k}A_i\geq1\right\},
\qquad
\mathrm{ObservedOnsetRecall}=\frac1K\sum_{k=1}^K A_{o_k}.$$

Each run contributes one possible success, regardless of length or repeated warnings. Day-level recall weights each high day instead. A long episode can therefore matter much more to one metric than the other. Persistence makes the distinction concrete. If a run lasts two days, copying the first high rating can warn for its second day. That covers the episode but does not anticipate its start. Perfect coverage would not mean perfect early warning. The code creates run identifiers before selecting high rows, requires two consecutive observed dates, checks the onset period and looks up the cached warnings.

Targets are never forward-filled to form an episode. A baseline can still forward-fill its input, which is a separate rule and can affect an apparent onset hit. The precision–recall curves show how the cached final scores behave across cutoffs. The dots retain the cutoffs selected on 2025 validation. The horizontal reference is final high-day prevalence: an unrelated warning rule would have average precision near that prevalence. I use the curves to describe the tradeoff, not select a more favorable test cutoff.
""")

code(r"""
observed_high = clean["anxiety_level"].ge(6) & clean["anxiety_level"].notna()
run_ids = observed_high.ne(observed_high.shift(fill_value=False)).cumsum()
episode_rows = []
for _, run in observed_high.loc[observed_high].groupby(run_ids.loc[observed_high]):
    if len(run) >= 2 and final_actual.index.min() <= run.index.min() <= final_actual.index.max():
        episode_rows.append({"Onset": run.index.min(), "End": run.index.max(), "Observed days": len(run),
                             "At file boundary": run.index.max() == clean.index.max()})
final_episodes = pd.DataFrame(episode_rows, columns=["Onset", "End", "Observed days", "At file boundary"])
final_high = final_actual.ge(6)
warning_rows = []
for name, cutoff in warning_cutoffs.items():
    warnings_for_days = final_predictions[name].ge(cutoff)
    tp = int((warnings_for_days & final_high).sum())
    fp = int((warnings_for_days & ~final_high).sum())
    fn = int((~warnings_for_days & final_high).sum())
    covered, onset_warned = [], []
    for episode in final_episodes.itertuples(index=False):
        covered.append(bool(warnings_for_days.loc[episode.Onset:episode.End].any()))
        onset_warned.append(bool(warnings_for_days.loc[episode.Onset]))
    warning_rows.append({"Model": name, "Frozen cutoff": cutoff, "Warning days": int(warnings_for_days.sum()),
                         "TP": tp, "FP": fp, "FN": fn,
                         "Precision": tp / (tp + fp) if tp + fp else np.nan,
                         "Recall": tp / (tp + fn) if tp + fn else np.nan,
                         "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
                         "Episode recall": np.mean(covered) if covered else np.nan,
                         "Onset recall": np.mean(onset_warned) if onset_warned else np.nan})
final_warning_scores = pd.DataFrame(warning_rows).set_index("Model")
display(final_warning_scores.round(4))
print(f"Observed high days: {int(final_high.sum())}/{len(final_high)}; onset-in-period episodes of at least two days: {len(final_episodes)}.")
display(final_episodes)

fig, ax = plt.subplots(figsize=(8, 4.8))
for name, color in [("Persistence", ORANGE), ("Ridge", BLUE), ("Random forest", "#16877d")]:
    precision, recall, _ = precision_recall_curve(final_high, final_predictions[name])
    ax.step(recall, precision, where="post", color=color, label=name)
    point = final_warning_scores.loc[name]
    ax.scatter(point["Recall"], point["Precision"], color=color, edgecolor="white", s=65, zorder=4)
ax.axhline(final_high.mean(), color=MUTED, linestyle="--", label="High-day prevalence")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.set_xlabel("Recall of observed high-anxiety days")
ax.set_ylabel("Precision of warnings")
ax.set_title("2026 precision–recall curves\nDots use cutoffs fixed on 2025 validation", pad=14)
ax.legend(fontsize=9)
fig.tight_layout()
plt.show()
""")
interp("final_warnings")

md(r"""
### 14.4 What is fixed after this evaluation

These results describe the selected procedures on this recorded period. I keep their choices and cutoffs fixed, including when validation and final results differ. Retuning after seeing these scores would need a new evaluation period. To answer my original question, I need to read these results alongside the ablations. A small gain over persistence does not establish that habits supplied it: history won nested training CV, while full inputs narrowly won later validation. Average error, severe-day misses and warnings also tell different parts of the story. The outcome is my self-rating, and the analysis does not estimate the effect of changing a habit. Section 15 checks coefficient uncertainty before I return to those interpretations in the discussion.
""")


md(r"""
## 15. How confident am I in the ridge coefficients?

The coefficient table gives one fitted set of weights. I want to know how much those weights could change before interpreting a small habit coefficient. I use two approaches. A Gaussian posterior describes uncertainty within a stated probability model. A block bootstrap refits the procedure on resampled stretches of the journal. They make different assumptions and give intervals with different meanings; neither supplies a causal habit effect. Both use the **1,083 pre-2026 development targets**, full inputs and the fixed ridge alpha. These are coefficients of the Section 14 refit, so they need not equal the original 899-row coefficients. This section does not retune the model or revisit the final predictions.

### 15.1 From a loss function to a probability model

Let $Z$ contain the imputed, standardized development inputs:

$$y_i=b+z_i^\top w+\epsilon_i,\qquad \epsilon_i\overset{\mathrm{iid}}\sim\mathcal N(0,\sigma^2).$$

The remaining errors are assumed independent, Gaussian and constant-variance after accounting for the inputs. Correlated predictors do not themselves violate that error assumption, but bounded daily self-ratings give me good reasons to treat it as a working model.

The slopes have a zero-centered Gaussian prior and the intercept a flat prior:

$$w\sim\mathcal N(0,\tau^2I),\qquad p(b)\propto1.$$

The prior favors moderate slopes while leaving the overall level free. Its variance is in squared rating points per squared standardized-input unit. Ignoring constants, the negative log posterior is

$$-\log p(w,b\mid Z,y)=\frac{\|y-b\mathbf1-Zw\|^2}{2\sigma^2}+\frac{\|w\|^2}{2\tau^2}+C.$$

Multiply by $2\sigma^2/n$ to get

$$\frac1n\|y-b\mathbf1-Zw\|^2+\alpha\|w\|^2,
\qquad \boxed{\alpha=\frac{\sigma^2}{n\tau^2}}.$$

This is the same ridge loss when **$\sigma^2/\tau^2=n\alpha$**. The fitting count matters because our loss averages squared errors. The probability interpretation is described in [van Wieringen's notes](https://arxiv.org/abs/1509.09169).
""")

md(r"""
### 15.2 Complete the square, then calculate the posterior

Center the inputs and targets: $Z_c=Z-\bar z$ and $y_c=y-\bar y$. After integrating out the flat-prior intercept, define

$$A=Z_c^\top Z_c+n\alpha I.$$

This is the penalized cross-product matrix. Posterior precision, or inverse covariance, is $A/\sigma^2$. Expanding the quadratic in the slopes and completing the square gives

$$w\mid Z,y,\sigma^2,\tau^2\sim\mathcal N(\mu,\Sigma),\qquad
\mu=A^{-1}Z_c^\top y_c,\qquad \Sigma=\sigma^2A^{-1}.$$

The posterior mean and mode both recover ridge's slopes. Under the stated Gaussian model and fixed variances, I can calculate this posterior directly without simulation. The code uses `solve` and checks its mean against the fitted ridge model.

For slope $j$, the marginal interval is

$$\mu_j\pm1.96\sqrt{\Sigma_{jj}}.$$

It contains approximately 95% posterior probability under the specified model and parameter choices. That is an individual interval, not simultaneous 95% coverage for all seventeen slopes. I need a noise variance to calculate widths. I use the development mean squared residual, $\hat\sigma^2=\mathrm{RSS}/n$, then set $\tau^2=\hat\sigma^2/(n\alpha)$. This plug-in is not an unbiased regularized-regression noise estimate and can include model bias. Alpha and variance uncertainty are not integrated out. For example, multiplying both variances by $c$ while keeping their ratio fixed leaves the posterior mean unchanged and multiplies widths by $\sqrt c$.

The widths therefore depend on the plug-in choice. Exact here means conditional on these choices and the fixed preprocessing, not a fully Bayesian treatment of the entire analysis. I check covariance symmetry and positive definiteness too. A slope interval is not an interval for tomorrow's observed rating; that would also include future residual noise.
""")

code(r"""
# Read the frozen development fit; do not refit or score any final-period model.
u_columns = list(ridge_columns_choice)
u_X = X_development[u_columns].copy()
u_y = y_development.to_numpy(dtype=float)
u_model = final_ridge_model
u_imputer = u_model.named_steps["imputer"]
u_scaler = u_model.named_steps["scaler"]
u_scratch_preprocessing = MedianStandardizerScratch().fit(u_X)
u_Z = u_scratch_preprocessing.transform(u_X)
np.testing.assert_allclose(u_Z,u_scaler.transform(u_imputer.transform(u_X)),atol=1e-12)
u_n, u_d = u_Z.shape
u_alpha = float(ridge_alpha_choice)
assert u_alpha > 0 and u_n == 1083
assert target_dates.loc[u_X.index].max() <= pd.Timestamp("2025-12-31")
u_Zc = u_Z - u_Z.mean(axis=0)
u_yc = u_y - u_y.mean()
u_A = u_Zc.T @ u_Zc + u_n * u_alpha * np.eye(u_d)
u_mean = np.linalg.solve(u_A, u_Zc.T @ u_yc)
u_intercept = u_y.mean() - u_Z.mean(axis=0) @ u_mean
u_residuals = u_y - (u_intercept + u_Z @ u_mean)
u_sigma2 = float(np.mean(u_residuals ** 2))
u_tau2 = u_sigma2 / (u_n * u_alpha)
u_cov = u_sigma2 * np.linalg.solve(u_A, np.eye(u_d))
u_se = np.sqrt(np.diag(u_cov))
np.testing.assert_allclose(u_mean, u_model.named_steps["ridge"].coef_, atol=1e-10)
np.testing.assert_allclose(u_intercept, u_model.named_steps["ridge"].intercept_, atol=1e-10)
np.testing.assert_allclose(u_cov, u_cov.T, atol=1e-12)
assert np.linalg.eigvalsh(u_cov).min() > 0
print(f"Development rows: {u_n}; slopes: {u_d}; alpha: {u_alpha:.7f}")
print(f"Plug-in residual variance: {u_sigma2:.4f}; prior variance: {u_tau2:.5f}")
print(f"sigma²/tau² = {u_sigma2/u_tau2:.5f}; n*alpha = {u_n*u_alpha:.5f}")
posterior_table = pd.DataFrame({"Development ridge": u_mean,
    "Posterior SD": u_se, "Credible lower": u_mean - 1.96*u_se,
    "Credible upper": u_mean + 1.96*u_se}, index=u_columns)
display(posterior_table.round(4))

# Calendar alignment matters: correlation uses pairs exactly lag days apart.
u_residual_calendar = pd.Series(u_residuals,
    index=pd.DatetimeIndex(target_dates.loc[u_X.index])).asfreq("D")
u_residual_acf = pd.Series({lag: u_residual_calendar.corr(u_residual_calendar.shift(lag))
                            for lag in range(1, 15)}, name="Residual correlation")
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(u_residual_acf.index, u_residual_acf, color=BLUE, width=0.65)
ax.axhline(0, color=MUTED, linewidth=0.8)
ax.set(xticks=[1, 3, 7, 14], xlabel="Calendar lag (days)", ylabel="Residual correlation",
       title="What dependence remains after the development ridge fit?")
fig.tight_layout()
plt.show()
print("Residual correlations at lags 1, 7, 14:", u_residual_acf.loc[[1,7,14]].round(3).to_dict())
""")

md(r"""
### 15.3 Resample stretches of days, not isolated rows

An ordinary pairs bootstrap samples individual $(x_t,y_t)$ examples and loses their local time dependence. I instead sample overlapping **14-day calendar blocks**, joining blocks until they reach the original calendar length. Dependence is retained inside a block and broken at its joins. [Politis](https://mathweb.ucsd.edu/~politis/impactBOOT.pdf) discusses why time-series resampling needs this care.

One replicate works as follows:

1. Put eligible development pairs on their full target-date calendar, keeping missing targets as empty positions.
2. Sample 14-day block starts with replacement, concatenate the positions and truncate to the original length.
3. Remove sampled positions with no usable target; keep the remaining input–target pairs together, including duplicates.
4. Refit `MedianStandardizerScratch` and `RidgeScratch` at the fixed alpha, then store the slopes in common units.

I run **1,000 replicates** with a fixed seed and use percentile endpoints:

$$[q_{0.025}(\hat w_j^*),\ q_{0.975}(\hat w_j^*)].$$

These are nominal bootstrap confidence intervals, not posterior credible intervals. They describe sampling variation of the regularized procedure. Bias, nonstationarity and finite blocks can affect coverage, so the endpoints are not automatically valid intervals for an unpenalized population slope. A fraction of positive replicates would not be a Bayesian probability that the sign is correct.

**Keep the units comparable.** Each replicate learns its own scale $s_j^*$. I convert the slope back to raw units and then into the original development standard-deviation units:

$$\tilde w_j^*=\frac{\hat w_j^*}{s_j^*}\,s_j.$$

Otherwise a coefficient change could just reflect a new scaler. The bootstrap also refits imputation, while the posterior conditions on the original design. A width difference cannot be assigned to time dependence alone. I resample already-built forecast pairs rather than rebuild history across unrelated block joins. Rebuilding would invent sequences that did not occur. Missing-target positions are retained until after block selection, so a gap does not silently become a pair of adjacent dates. Fourteen days is a working choice. I also run **400 replicates at seven days and 400 at 28 days**, reporting sensitivity without selecting the most convenient result. Missing positions make usable sample sizes vary, so a replicate's summed-loss penalty corresponds to $n^*\alpha$.
""")

code(r"""
# Build a calendar-position -> eligible development-row lookup.
u_target_index = pd.DatetimeIndex(target_dates.loc[u_X.index])
u_calendar = pd.date_range(u_target_index.min(), u_target_index.max(), freq="D")
u_lookup = pd.Series(np.arange(u_n), index=u_target_index).reindex(u_calendar)
u_row_lookup = u_lookup.fillna(-1).to_numpy(dtype=int)
assert len(u_calendar) - u_n == int(u_lookup.isna().sum())

def moving_block_rows(row_lookup, block_days, rng):
    "Sample calendar blocks, then remove ineligible target positions."
    total = len(row_lookup)
    if not 1 <= block_days <= total:
        raise ValueError("Block length must fit inside the calendar")
    starts = rng.integers(0, total - block_days + 1,
                          size=int(np.ceil(total / block_days)))
    positions = (starts[:, None] + np.arange(block_days)).ravel()[:total]
    rows = row_lookup[positions]
    return rows[rows >= 0], positions

def bootstrap_ridge_coefficients(block_days, replicates, seed):
    rng = np.random.default_rng(seed)
    coefficients, sample_sizes = [], []
    for _ in range(replicates):
        rows, _ = moving_block_rows(u_row_lookup, block_days, rng)
        processing = MedianStandardizerScratch().fit(u_X.iloc[rows])
        fit = RidgeScratch(u_alpha).fit(processing.transform(u_X.iloc[rows]),u_y[rows])
        raw_slopes = fit.coef_ / processing.scale_
        coefficients.append(raw_slopes * u_scratch_preprocessing.scale_)
        sample_sizes.append(len(rows))
    return np.asarray(coefficients), np.asarray(sample_sizes)

# Check that blocks really contain adjacent calendar positions and repeat by seed.
test_rows, test_positions = moving_block_rows(u_row_lookup, 14, np.random.default_rng(156))
again_rows, again_positions = moving_block_rows(u_row_lookup, 14, np.random.default_rng(156))
np.testing.assert_array_equal(test_positions, again_positions)
np.testing.assert_array_equal(test_rows, again_rows)
assert (test_rows >= 0).all() and (test_rows < u_n).all()
for start in range(0, len(test_positions), 14):
    assert np.all(np.diff(test_positions[start:start+14]) == 1)

u_bootstrap, u_boot_sizes = bootstrap_ridge_coefficients(14, 1000, 156)
assert u_bootstrap.shape == (1000, u_d) and np.isfinite(u_bootstrap).all()
u_lower, u_upper = np.quantile(u_bootstrap, [0.025, 0.975], axis=0)
uncertainty_table = posterior_table.copy()
uncertainty_table["Block lower"] = u_lower
uncertainty_table["Block upper"] = u_upper
uncertainty_table["Posterior width"] = 3.92*u_se
uncertainty_table["Block width"] = u_upper-u_lower
uncertainty_table["Width ratio"] = (u_upper-u_lower)/(3.92*u_se)
uncertainty_table["Posterior excludes zero"] = (u_mean-1.96*u_se > 0) | (u_mean+1.96*u_se < 0)
uncertainty_table["Block excludes zero"] = (u_lower > 0) | (u_upper < 0)
display(uncertainty_table.round(4))
print(f"Calendar positions: {len(u_calendar)}; excluded target positions: {int(u_lookup.isna().sum())}")
print(f"Bootstrap usable rows: {u_boot_sizes.min()}–{u_boot_sizes.max()}; median {np.median(u_boot_sizes):.0f}")

sensitivity_rows = []
for length, count in [(7, 400), (14, 1000), (28, 400)]:
    draws = u_bootstrap if length == 14 else bootstrap_ridge_coefficients(length, count, 156+length)[0]
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    sensitivity_rows.append({"Block days": length, "Replicates": count,
        "Median interval width": np.median(upper-lower),
        "Slopes excluding zero": int(((lower>0)|(upper<0)).sum())})
u_sensitivity = pd.DataFrame(sensitivity_rows).set_index("Block days")
display(u_sensitivity.round(4))
""")

md(r"""
### 15.4 Reading the intervals before making a claim

The plot separates core history, habits and supporting calendar/observation inputs. Blue shows conditional posterior credible intervals with the fitted ridge slopes. Orange shows bootstrap percentile intervals with bootstrap medians. Their centers can differ because resampling changes the empirical fitting distribution. When an interval crosses zero, it leaves the sign unresolved; it does not establish that the relationship is zero. A missingness slope may also depend on a rare recording pattern, and a binary feature's coefficient is still per development standard deviation rather than its full 0-to-1 transition. Today's anxiety and its averages overlap. Uncertainty in one conditional slope is not uncertainty in the history group's overall forecasting value. I read these intervals with the ablations rather than use them as feature-selection tests.
""")

code(r"""
core_history = [c for c in u_columns if c == "anxiety_today" or c.startswith("anxiety_mean_")]
# Keep observed habits together; show missingness companions in their own panel.
core_habits = [c for c in u_columns if feature_dictionary.loc[c, "domain"] in
               ["sleep", "exercise", "socializing"] and "missing" not in c]
other_inputs = [c for c in u_columns if c not in core_history + core_habits]
fig, axes = plt.subplots(3, 1, figsize=(9, 11), gridspec_kw={"height_ratios": [3, 5, 9]})
for ax, columns, title in zip(axes, [core_history, core_habits, other_inputs],
                            ["Anxiety history", "Recorded habits and sleep shortfall", "Calendar and observation pattern"]):
    for position, name in enumerate(columns):
        row = uncertainty_table.loc[name]
        ax.plot([row["Credible lower"], row["Credible upper"]], [position-.13]*2, color=BLUE, linewidth=2.5)
        ax.scatter(row["Development ridge"], position-.13, color=BLUE, s=24, zorder=3)
        ax.plot([row["Block lower"], row["Block upper"]], [position+.13]*2, color=ORANGE, linewidth=2.5)
        ax.scatter(np.median(u_bootstrap[:, u_columns.index(name)]), position+.13, color=ORANGE, s=24, zorder=3)
    ax.axvline(0, color=MUTED, linestyle="--", linewidth=1)
    ax.set_yticks(range(len(columns)), [c.replace("_", " ") for c in columns], fontsize=9)
    ax.set_ylim(len(columns)-.5, -.5)
    ax.set_title(title, pad=10)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Rating points per development standard deviation of the input")
fig.legend(handles=[Line2D([0],[0],color=BLUE,marker="o",label="95% conditional credible interval"),
                    Line2D([0],[0],color=ORANGE,marker="o",label="95% block-bootstrap percentile interval")],
           loc="lower center", ncol=1, bbox_to_anchor=(.57,.005), fontsize=9)
fig.suptitle("How stable are the ridge slopes?\nPre-2026 data only; intervals have different assumptions", fontsize=14, y=.995)
fig.tight_layout(rect=(0,.065,1,.95), h_pad=2)
plt.show()
print("Core habit rows:")
display(uncertainty_table.loc[core_habits, ["Development ridge", "Credible lower", "Credible upper",
    "Block lower", "Block upper", "Width ratio"]].round(4))
""")
interp("uncertainty_results")

md(r"""
### 15.5 What these calculations leave unresolved

Both methods hold the feature design and selected alpha fixed. The posterior also conditions on preprocessing and plug-in variance; the bootstrap refits preprocessing. Neither repeats all the window, horizon and feature searches, and neither gives simultaneous coverage for seventeen claims. Block resampling assumes a reasonably stable, weakly dependent process. Almost three years of my life may not satisfy that well. Fourteen-day blocks lose longer structure at their joins, and the sensitivity runs do not establish an optimal block size. The forecast pairs also carry their original histories rather than form a new simulated daily sequence.

Wider block intervals would not prove that autocorrelation caused the difference; narrower ones would not disprove it. Prior shrinkage, changing inputs and preprocessing also matter. The residual plot has no independent-day significance bands, and an in-sample fit can hide dependence.
These calculations describe the fitted weights and their sensitivity. They do not establish what would happen to my anxiety if I changed a habit.
""")

md(r"""
## 16. What I learned from my own journal

### 16.1 Answering the question I started with

I wanted to know whether the habits I recorded could help me understand tomorrow's anxiety. The clearest result is that **recent anxiety is useful, and the selected models improve modestly on copying today's rating. The habits' extra forecasting value is less consistent.** On the 282 observed 2026 targets, persistence has MAE **1.6206**, ridge **1.5373** and the library forest **1.5460**. Ridge saves about **0.0833 points per forecast on average**, a **5.1% reduction** relative to persistence. That gain is small beside the remaining average miss of roughly one and a half points. The **0.0087-point** ridge–forest gap gives little basis for a broad family ranking.
The ablations give a less consistent answer about habits. Nested training CV favors history/calendar ridge, **1.3873 versus 1.4134** for full inputs. Later validation slightly favors full ridge, **1.2955 versus 1.3121**, and full forest gains only about **0.0096 points** over its history version. Those changing, small differences do not show a stable lifestyle contribution. The final scorecard evaluates the selected procedures; it does not add a 2026 history-only comparison that isolates habits.
This is not an answer to whether those habits help me in daily life. Their information may already be reflected in today's anxiety, their measurements may be coarse, or their relationship may vary over time. These are possible explanations, not mechanisms the analysis has identified. What I can say is that these recorded inputs have not shown a consistent extra advantage for this forecasting task.

### 16.2 The comparisons changed how I judged the models

| Comparison | What it tested | What I can take from it |
|---|---|---|
| Ridge feature ablation | Do habits add beyond recent anxiety and calendar? | No improvement in the nested training comparison; later validation gives a small, different ranking. |
| Forest and forest ablation | Do thresholds and interactions improve the forecast? | They can be represented, but the selected forest does not beat ridge's final average error; lifestyle gains are small on validation. |
| Shuffled versus chronological CV | Does the evaluation match forecasting into the future? | Shuffled fitting uses later dates to predict earlier ones; expanding folds match the intended direction. The observed score difference is a diagnostic, not a universal correction factor. |
| Windows and horizons | How much history, and how far ahead? | Tomorrow remains the task; the three-versus-seven-day window difference is tiny, while three-day forecasts have larger absolute errors. |

Implementing the models helped me understand their assumptions. Ridge's two solvers agree once rows, preprocessing, intercept handling and alpha match. The tree's split calculation reduces within-leaf squared error, and a forest averages different partitions. A correct or more flexible implementation still has to earn its place through later-date forecasts. The uncertainty results fit that distinction. Current anxiety and its three-day mean stay positive under both interval methods. Most habit intervals cross zero; sleep quality remains positive conditionally, without identifying an intervention effect. Block intervals are not consistently wider, and the plotted residual correlations are small. The result differs from my initial expectation, so I report the observed widths rather than assuming block intervals must be wider.
A stable coefficient sign does not necessarily add useful forecasting accuracy. Equally, uncertainty in one overlapping coefficient does not make its whole feature group useless. I use the intervals to describe coefficient uncertainty and the ablations to assess added forecasting value.

### 16.3 Predicting an average day is different from anticipating a bad one

The average improvement leaves substantial severe-day errors. At observed rating 8, ridge underpredicts by **2.296 points on average**; at 9, by **3.599**. These groups contain only **15 and seven days**. Low ratings are often overpredicted too. A smooth-looking forecast line can therefore hide misses at the extremes. The warnings make another tradeoff visible. At the cutoff chosen on validation, ridge detects **51 of 72** high days and persistence **46**. Ridge also gives **40 false alarms**, compared with **26**. The five extra detections come with fourteen extra false alarms. Persistence has higher F1, ridge higher recall.

I have not established what real-world action a warning should trigger, so I have not established which warning tradeoff would be most useful to me. Persistence covers all **15 observed episodes**, often by warning after the first high day. Ridge warns for **six observed run starts**, but some boundaries are uncertain because of missing ratings, including 5 April. These results do not give me dependable prediction of new episodes. They remain forecasts of a self-rating, not a basis for diagnosis or treatment decisions.

### 16.4 What limits the conclusion

**One person, one series.** These are repeated observations of me, not 1,380 independent people. The results do not establish performance for someone else. Treating equal steps of the 0–10 self-rating as equal numerical distances is also a modeling approximation.

**Timing.** I assume an issue evening's inputs were available before the following target evening. The code respects that boundary, but dates without timestamps cannot verify original recording times or later revisions.

**Changing periods and repeated choices.** Circumstances, habits and rating patterns may change. One chronological final block cannot represent every future period. I also explored 2026 before scoring it; it was excluded from fitting and tuning, but the analysis was not developed completely blind to that year. Trying several windows and feature sets adds selection uncertainty that the coefficient intervals do not fully include.

**Prediction and personal change.** Habits and anxiety can influence each other or share unmeasured causes. Including current anxiety may absorb information through which an earlier habit operates. Neither correlations, coefficients nor removals identify what would happen if I changed a habit. The analysis cannot confirm or refute the broad therapeutic idea that motivated the journal.

The cumulative-sleep question also remains only partly addressed. The recurrence builds in accumulation, and the whole-sleep ablation removes more than that feature. It does not isolate the recurrence or establish that successive poor nights have a nonlinear effect beyond individual nights.
""")

md(r"""
### 16.5 Would a different loss improve MAE?

Ridge and these trees fit squared error, while my main score is absolute error. I therefore check a model that predicts the conditional median. At quantile 0.5, pinball loss is half an absolute residual, so the penalized objective is

$$\frac{1}{2n}\sum_i|y_i-b-z_i^\top w|+\gamma\sum_j|w_j|.$$

Gamma is an **L1** penalty parameter, not ridge's L2 alpha. Changing both the loss and penalty means this comparison cannot isolate the loss change alone. The [QuantileRegressor documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html) gives the reference objective. I added this during the final review, **after seeing Section 14**. I choose among $\gamma=0,0.001,0.01,0.1$ on the original training folds and score history/calendar and full versions on the existing 2025 validation block. Every fit learns its own preprocessing. A training-median baseline also gives absolute loss a suitable constant reference. This extra comparison does not change the procedures or cutoffs evaluated in Section 14. Any validation gain here is further development evidence after many earlier comparisons. A changed procedure would need new prospective evaluation before I could claim better future performance.
""")

code(r"""
from sklearn.linear_model import QuantileRegressor

AUDIT_MEDIAN_PENALTIES = [0., 0.001, 0.01, 0.1]
audit_folds = cv_splits["Expanding TimeSeriesSplit"]
audit_search_rows, audit_comparison_rows = [], []
for name in ["History + calendar", "Full"]:
    columns = c1_feature_sets[name]
    best = None
    for penalty in AUDIT_MEDIAN_PENALTIES:
        oof = pd.Series(np.nan, index=X_train.index, dtype=float)
        for fit, score in audit_folds:
            fit_x, score_x = X_train.iloc[fit][columns], X_train.iloc[score][columns]
            assert target_dates.loc[fit_x.index].max() <= score_x.index.min()
            model = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                ("median", QuantileRegressor(quantile=0.5, alpha=penalty, solver="highs")),
            ]).fit(fit_x, y_train.iloc[fit])
            oof.iloc[score] = model.predict(score_x)
        cv_mae = mean_absolute_error(y_train.loc[common_cv_dates], oof.loc[common_cv_dates])
        audit_search_rows.append({"Feature set": name, "L1 penalty": penalty, "CV MAE": cv_mae})
        if best is None or cv_mae < best["mae"]:
            best = {"penalty": penalty, "mae": cv_mae}
    fitted = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("median", QuantileRegressor(quantile=0.5, alpha=best["penalty"], solver="highs")),
    ]).fit(X_train[columns], y_train)
    prediction = fitted.predict(X_val[columns])
    audit_comparison_rows.append({"Procedure": f"Median regression: {name}",
        "Selected L1 penalty": best["penalty"], "Selected training CV MAE": best["mae"],
        **regression_scores(y_val, prediction, validation_baselines["Persistence"])})
    print(f"Development-only median regression complete: {name}", flush=True)

audit_median_oof = pd.Series(np.nan, index=X_train.index, dtype=float)
for fit, score in audit_folds:
    audit_median_oof.iloc[score] = float(y_train.iloc[fit].median())
audit_comparison_rows.append({"Procedure": "Training median baseline", "Selected L1 penalty": np.nan,
    "Selected training CV MAE": mean_absolute_error(y_train.loc[common_cv_dates], audit_median_oof.loc[common_cv_dates]),
    **regression_scores(y_val, np.full(len(y_val), y_train.median()), validation_baselines["Persistence"])})
for name in ["Ridge", "Persistence"]:
    scores = validation_evaluator.metrics().loc[name].to_dict()
    audit_comparison_rows.append({"Procedure": f"Earlier validation reference: {name}",
        "Selected L1 penalty": np.nan, "Selected training CV MAE": np.nan, **scores})
audit_method_comparison = pd.DataFrame(audit_comparison_rows).set_index("Procedure")
display(pd.DataFrame(audit_search_rows).round(5))
display(audit_method_comparison.round(4))
print("Audit experiment uses no 2026 inputs, targets, predictions or warning cutoffs.")
""")

interp("audit_method_results")

md(r"""
#### Median regression from scratch

I use sklearn above as a reference and now solve the same selected problem myself. The scratch class calls NumPy for array and linear-system operations, not a regression or optimization solver.

Absolute loss has a corner at zero, so the smooth ridge derivative is not enough. I use **ADMM** to split the calculation into simpler updates and bring their answers into agreement. Write $A=[\mathbf1,Z]$, $\theta=(b,w)$ and $P=[0,I]$, so $P\theta$ extracts the slopes. Multiplying the objective by $2n$ leaves its minimizer unchanged:

$$\min_{\theta,r,v}\ \|r\|_1+\lambda\|v\|_1,
\qquad A\theta+r=y,\quad P\theta=v,\quad\lambda=2n\gamma.$$

Here $r$ represents residuals and $v$ the penalized slopes. The zero intercept column in $P$ leaves $b$ unpenalized. With positive numerical settings $\rho_r,\rho_v$, the updates are

$$\theta^{k+1}=(\rho_r A^\top A+\rho_v P^\top P)^{-1}
[\rho_r A^\top(y-r^k-u_r^k)+\rho_v P^\top(v^k-u_v^k)],$$

$$r^{k+1}=S_{1/\rho_r}(y-A\theta^{k+1}-u_r^k),\qquad
v^{k+1}=S_{\lambda/\rho_v}(P\theta^{k+1}+u_v^k),$$

$$u_r^{k+1}=u_r^k+A\theta^{k+1}+r^{k+1}-y,\qquad
u_v^{k+1}=u_v^k+P\theta^{k+1}-v^{k+1}.$$

Soft thresholding is $S_c(z)=\operatorname{sign}(z)\max(|z|-c,0)$, applied to each entry. It solves an absolute-value-plus-quadratic subproblem: $S_{0.2}(0.7)=0.5$, while $S_{0.2}(0.1)=0$. The scaled dual variables $u$ accumulate disagreement in the constraints. I use $\rho_r=1,\rho_v=n$ as solver settings, not extra statistical penalties selected on validation.

To check proximity to the optimum, I construct a dual vector $q$ satisfying $\mathbf1^\top q=0$, $\|q\|_\infty\leq1$ and $\|Z^\top q\|_\infty\leq\lambda$. Its value $y^\top q$ is a lower bound on the scaled minimum. Centering and rescaling make the positive-penalty candidate feasible; at gamma zero I project into the null space of $A^\top$.

The stopping check is the primal–dual gap divided by $2n$, restoring the original objective units. I require at most $10^{-6}$. It measures optimizer accuracy, not the accuracy of a future rating forecast.

I compare objectives and validation predictions with sklearn. Absolute loss can have nonunique minimizing coefficients, so equal coefficients are not a general requirement. Preprocessing also uses the scratch transformer. [Boyd et al.](https://stanford.edu/~boyd/papers/admm_distr_stats.html) give the ADMM background; the specific updates and checks are below.
""")

code(r"""
class MedianRegressionScratch:
    '''Median regression with L1 slopes, solved by explicit ADMM updates.'''
    def __init__(self, penalty=0.01, tolerance=1e-6, max_iter=200000):
        if not np.isfinite(penalty) or penalty < 0:
            raise ValueError('penalty must be finite and nonnegative')
        self.penalty, self.tolerance, self.max_iter = float(penalty), tolerance, max_iter

    @staticmethod
    def soft_threshold(values, threshold):
        return np.sign(values) * np.maximum(np.abs(values)-threshold, 0.)

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or len(y) == 0:
            raise ValueError('Expected nonempty X (n,d) and y (n,)')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Supply finite preprocessed inputs and observed targets')
        n, self.n_features_in_ = X.shape
        A = np.column_stack([np.ones(n), X])
        # Multiplying the whole objective by 2n preserves its minimizer.
        lam, rho_r, rho_v = 2*n*self.penalty, 1., float(n)
        P = np.column_stack([np.zeros(self.n_features_in_), np.eye(self.n_features_in_)])
        system = rho_r*A.T@A + rho_v*P.T@P
        # Cache a linear-system operator; no regression/optimization library is used.
        inverse_system = np.linalg.solve(system, np.eye(len(system)))
        theta = np.r_[np.median(y), np.zeros(self.n_features_in_)]
        residual, slopes = y-A@theta, theta[1:].copy()
        dual_r, dual_v = np.zeros(n), np.zeros(self.n_features_in_)
        if lam == 0:
            null_projector = np.eye(n) - A @ np.linalg.pinv(A)
        self.history_ = []
        for iteration in range(1, self.max_iter+1):
            theta = inverse_system @ (rho_r*A.T@(y-residual-dual_r) + rho_v*P.T@(slopes-dual_v))
            fitted = A@theta
            residual = self.soft_threshold(y-fitted-dual_r, 1/rho_r)
            slopes = self.soft_threshold(theta[1:]+dual_v, lam/rho_v)
            dual_r += fitted + residual - y
            dual_v += theta[1:]-slopes
            if iteration == 1 or iteration % 25 == 0:
                primal = np.abs(y-fitted).sum() + lam*np.abs(theta[1:]).sum()
                v = -rho_r*dual_r
                # Make a feasible dual vector to obtain a genuine lower bound.
                if lam == 0:
                    v = null_projector @ v
                    v /= max(1., np.max(np.abs(v)))
                else:
                    v = v-v.mean()
                    v /= max(1., np.max(np.abs(v)), np.max(np.abs(X.T@v))/lam)
                dual = float(y@v)
                gap = (primal-dual)/(2*n)
                self.history_.append((iteration, primal/(2*n), dual/(2*n), gap))
                if gap < -1e-8:
                    raise RuntimeError('A dual bound exceeded the primal objective')
                if gap <= self.tolerance:
                    self.n_iter_, self.duality_gap_ = iteration, max(0., gap)
                    break
        else:
            raise RuntimeError('Median-regression iterations did not reach the objective-gap tolerance')
        self.intercept_, self.coef_ = float(theta[0]), theta[1:].copy()
        self.objective_ = float((np.abs(y-self.predict(X)).mean()/2) + self.penalty*np.abs(self.coef_).sum())
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if not hasattr(self, 'coef_'):
            raise ValueError('Fit before predicting')
        if X.ndim != 2 or X.shape[1] != self.n_features_in_ or not np.isfinite(X).all():
            raise ValueError('Prediction inputs must be finite with the fitted feature count')
        return X@self.coef_ + self.intercept_
""")

code(r"""
# A small outlier example tests the unpenalized and penalized objectives.
median_test_X = np.arange(12,dtype=float).reshape(-1,1)
median_test_y = 1+0.5*median_test_X[:,0]
median_test_y[-1] += 20
for penalty in [0.,0.01]:
    custom = MedianRegressionScratch(penalty).fit(median_test_X,median_test_y)
    reference = QuantileRegressor(quantile=0.5,alpha=penalty,solver="highs").fit(median_test_X,median_test_y)
    reference_objective = np.mean(np.abs(median_test_y-reference.predict(median_test_X)))/2 + penalty*np.abs(reference.coef_).sum()
    assert abs(custom.objective_-reference_objective) <= 2e-6
    assert custom.duality_gap_ <= custom.tolerance

median_scratch_rows = []
median_scratch_models = {}
for name in ["History + calendar","Full"]:
    columns = c1_feature_sets[name]
    candidates = pd.DataFrame(audit_search_rows).query("`Feature set` == @name")
    penalty = float(candidates.loc[candidates["CV MAE"].idxmin(),"L1 penalty"])
    preprocessing = MedianStandardizerScratch().fit(X_train[columns])
    fit_z, val_z = preprocessing.transform(X_train[columns]), preprocessing.transform(X_val[columns])
    custom = MedianRegressionScratch(penalty).fit(fit_z,y_train)
    reference = QuantileRegressor(quantile=0.5,alpha=penalty,solver="highs").fit(fit_z,y_train)
    reference_objective = np.abs(y_train.to_numpy()-reference.predict(fit_z)).mean()/2 + penalty*np.abs(reference.coef_).sum()
    assert abs(custom.objective_-reference_objective) <= 2e-6
    custom_prediction = custom.predict(val_z)
    reference_prediction = reference.predict(val_z)
    median_scratch_rows.append({"Feature set":name,"Updates":custom.n_iter_,
        "Primal-dual gap":custom.duality_gap_,"Scratch objective":custom.objective_,
        "Library objective":reference_objective,
        "Maximum validation prediction difference":np.max(np.abs(custom_prediction-reference_prediction)),
        "Scratch validation MAE":mean_absolute_error(y_val,custom_prediction),
        "Library validation MAE":mean_absolute_error(y_val,reference_prediction)})
    median_scratch_models[name]=(preprocessing,custom)
median_scratch_comparison=pd.DataFrame(median_scratch_rows).set_index("Feature set")
display(median_scratch_comparison)
print("Scratch median optimizer verified; no 2026 forecasts or model choices changed.")
""")

interp("median_scratch_results")



md(r"""
## 17. Methods, references and reproducibility

### 17.1 Methods and documentation

These sources support the methods and implementation details. 

| Source | What I used it for |
|---|---|
| van Wieringen, W. N. (2015, revised 2026). [Lecture notes on ridge regression](https://arxiv.org/abs/1509.09169). | Ridge regularization and its connection to Gaussian-prior regression, Sections 7, 10 and 15. |
| Boyd, S., Parikh, N., Chu, E., Peleato, B., and Eckstein, J. (2011). [Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers](https://stanford.edu/~boyd/papers/admm_distr_stats.html). *Foundations and Trends in Machine Learning*, 3(1), 1–122. | ADMM and soft-thresholding background for the scratch median optimizer in Section 16.5. |
| Breiman, L. (2001). [Random Forests](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf). *Machine Learning*, 45, 5–32. | Bootstrap aggregation and randomized feature selection; regression-tree/forest explanation in Section 13. |
| Politis, D. N. (2003). [The impact of bootstrap methods on time series analysis](https://mathweb.ucsd.edu/~politis/impactBOOT.pdf). *Statistical Science*, 18(2), 219–230. | Why dependent observations call for time-series resampling and why block assumptions matter in Section 15. |
| pandas documentation: [to_datetime](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html). | Explicit date parsing and the mixed-format demonstration in Section 4. |
| NumPy documentation: [linalg.solve](https://numpy.org/doc/2.4/reference/generated/numpy.linalg.solve.html). | Solving the linear systems in the scratch ridge and posterior calculations. |
| scikit-learn documentation: [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html). | Objective normalization and training-fitted preprocessing, Sections 7–12. |
| scikit-learn documentation: [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). | Expanding folds and the equal-spacing qualification, Sections 8–13. Calendar gaps are retained and fold spans are audited explicitly. |
| scikit-learn documentation: [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html). | Squared-error trees, bootstrap sampling, feature subsets and OOB diagnostics, Section 13. |
| scikit-learn documentation: [precision_recall_curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html). | Threshold alignment and the extra curve endpoint, Section 14. |
| scikit-learn documentation: [QuantileRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.QuantileRegressor.html). | Conditional-median regression, pinball loss and L1 penalty in the additional development check, Section 16.5. |



### 17.2 Reproducing the notebook

Open the notebook from the `My anaxiety analysis` directory, install the adjacent `requirements.txt`, restart the kernel and run the cells in order. The saved results were produced with **Python 3.11.9, NumPy 2.4.6, pandas 3.0.6, scikit-learn 1.9.1, SciPy 1.17.1 and Matplotlib 3.11.2**. Randomized experiments have fixed seeds; another system can still show small floating-point differences.
`anxiety_pipeline.ipynb` is the main notebook with saved outputs. `build_notebook.py` stores its cells, while `interpretations.py` stores result commentary. Running the generator recreates the source and clears outputs, so a rebuilt notebook needs execution afterward. Section 4 regenerates the cleaned CSV from the raw file. The review used a fresh kernel and checked date alignment, fitting-label availability, scratch implementations, the posterior calculation and final score consistency. The extra median-regression comparison uses pre-2026 development data and is labeled as a later check. It does not replace the fixed final evaluation.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3 (Capstone)", "language": "python"},
    "language_info": {"name": "python"},
}
nbf.write(nb, NOTEBOOK)
print(f"Wrote {NOTEBOOK} with {len(cells)} cells")
