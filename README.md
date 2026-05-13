# Feature Weight Analysis (LogLift / PMI / Markov Reward)

This project provides an interactive Python application to compute **feature weights** for a chosen **target label** using one or more of the following algorithms:

- **LogLift** (log-lift / log uplift)
- **PMI** (Pointwise Mutual Information)
- **Markov Reward** (reward scoring based on a Markov-chain transition model)

The tool supports **two data sources**:

- **CSV file** (recommended for quick local runs)
- **Spark table** (Hive-enabled Spark session)

Because **different files or environments may use different table names (or “list” names)**, the application **prompts you at runtime** to specify which dataset you want to load:

- For **CSV**, you select the file using a file picker.
- For **Spark**, you type the **database.table** name into the UI (and can test the connection before running).

> Note: The current codebase reads **CSV** (not Excel `.xlsx`) and **Spark tables**. If your “spreadsheet” is an Excel workbook with multiple sheets/lists, see the section **“How to Identify Available List/Sheet Names”** and export the desired sheet to CSV.

---

## What the App Expects (Input Schema)

Your dataset must contain (or be mapped to) these logical fields:

- `cust_id`: user/customer identifier
- `event_time`: event timestamp (string or datetime-like; must be parseable)
- `feature`: a categorical feature (e.g., “small category”)
- `label`: a categorical label (e.g., “big category”)

In the UI you map your real column names to:

- **cust_id column**
- **event_time column**
- **feature column**
- **label column**l

You also provide:

- **Target label value** (e.g., `Financing`)  
  The app will treat **all features belonging to that label** as the “target feature set”, then compute weights for all other features.

---

## Installation Requirements

### Python
- Python 3.9+ recommended

### Required Packages (CSV mode)
- `pandas`
- `tkinter` (usually included with Python on Windows)

Install pandas:

```bash
pip install pandas
```

### Optional Packages (Spark mode)
- `pyspark` (and access to your Spark/Hive environment)

```bash
pip install pyspark
```

> Spark/Hive connectivity (metastore, kerberos, cluster config, etc.) depends on your environment. The app includes a **Test Connection** button to validate that the table can be read.

---

## How to Run

The repository contains a single script:

- `RewardCalculatingSys.py`

### 1) GUI Mode (Default)

Run:

```bash
python RewardCalculatingSys.py
```

This starts a Tkinter GUI with three tabs:

- **Data Source**
- **Algorithms**
- **Results**

### 2) CLI Mode (Legacy LogLift Only)

Run:

```bash
python RewardCalculatingSys.py --cli
```

CLI mode runs the original interactive loglift workflow (Spark required).

---

## Runtime Interaction: Choosing Your Dataset (“List/Table Name”)

### CSV Source
In **Data Source → CSV**:

1. Click **Choose File** and select a `.csv`.
2. Click **Load CSV**.
3. The app shows a preview (first 200 rows) and populates dropdowns for column mapping.

This is how you select which “list” (dataset) you want to view/analyze when you have multiple spreadsheet exports: **each exported sheet/list becomes a separate CSV file**, and you pick the one you want.

### Spark Source
In **Data Source → Spark**:

1. Enter:
   - `master` (e.g., `local[*]` or your cluster master)
   - `table name` (e.g., `db.table`)
   - optional `dt` filter value (if your table is partitioned by `dt`)
2. Click **Test Connection** to verify the table is readable and preview rows.

This is the runtime mechanism that handles varying table/list names across environments.

---

## Algorithm Selection and Parameters

Go to **Algorithms** tab:

### Selecting Algorithms
- You can select **LogLift** and **PMI** together.
- If you select **Markov Reward** together with other algorithms, the app prompts you to confirm **running Markov Reward alone** (recommended), otherwise it cancels.

### Controlling Execution Order
The **Execution Order** list reflects selected algorithms.

- Use **Up/Down** to reorder.
- When you click **Start Analysis**, algorithms run **in the selected order**.

### Parameter Panels

#### LogLift
- `mincount`: minimum occurrences per feature (filters rare features)
- `smoothing`: smoothing constant to avoid division by zero

#### PMI
- `window_size (days)`: expands positives to ±N days around target occurrences (0 means exact-day only)
- `mincount`: minimum occurrences per feature
- `smoothing`: smoothing constant for PMI calculation

#### Markov Reward
- `gamma`: discount factor (0–1)
- `iterations`: max iterations for value iteration
- `max_states`: top-N most frequent features used as states (plus target features)

---

## Usage Examples

### Example A: CSV + LogLift + PMI

Assume your CSV has columns:

- `cust_id`
- `event_time`
- `subclass` (feature column)
- `category` (label column)

Steps:

1. Data Source → CSV → choose `events.csv` → Load CSV
2. Field Mapping:
   - cust_id column: `cust_id`
   - event_time column: `event_time`
   - feature column: `subclass`
   - label column: `category`
   - target label value: `Financing`
3. Algorithms:
   - Select `loglift` and `PMI`
   - Set PMI window size to `3` (optional)
4. Click **Start Analysis**

Expected outputs (in the GUI):

- A **LogLift** result tab:
  - table with columns such as `feature_name`, `count`, `positive`, `pgroup`, `pglobal`, `lift`, `loglift`
  - a Top-20 bar chart by `loglift`
- A **PMI** result tab:
  - table with columns such as `feature_name`, `feature_userday`, `cooccur_userday`, `pmi`
  - a Top-20 bar chart by `pmi`

Export:

- Click **Export CSV** or **Export JSON** inside each result tab.

### Example B: Spark + Markov Reward Only

Steps:

1. Data Source → Spark:
   - master: `local[*]`
   - table name: `yxxx_temp_events_behavior_dt1_eui`
   - dt filter: `20260101` (optional)
   - click **Test Connection**
2. Field Mapping:
   - select your real feature/label columns from dropdowns
   - target label value: `Financing`
3. Algorithms:
   - select only **Markov Reward**
   - set gamma: `0.9`
4. Click **Start Analysis**

Expected outputs:

- A **Markov Reward** result tab with `feature_name` and `markov_reward` scores and a Top-20 chart.

---

## Expected Output Semantics

### LogLift
For each feature:

- `pgroup`: probability of label-positive days among days where the feature appears
- `pglobal`: global positive rate
- `lift`: `(pgroup + smoothing) / (pglobal + smoothing)`
- `loglift`: `log(lift)`

Higher `loglift` suggests stronger association with the target label-derived positive definition.

### PMI
PMI ranks features by association to positive days:

`PMI(feature, positive) = log( P(feature ∧ positive) / (P(feature) · P(positive)) )`

The optional **window size** expands positives to capture near-time associations.

### Markov Reward
Builds a transition graph between consecutive features per user (ordered by event time), then performs value iteration to estimate a discounted reward of reaching target features.

---

## Troubleshooting

### 1) “pyspark not installed” / Spark source fails
- Install pyspark:

```bash
pip install pyspark
```

- Use **CSV mode** if you don’t need Spark.

### 2) “Test Connection” fails for Spark tables
Common causes:
- Wrong `db.table` name
- Missing Hive support / metastore connectivity in your environment
- Missing authentication (kerberos) or cluster config

Try:
- Confirm the table exists in your Spark SQL environment.
- Test in a Spark shell / notebook first.
- Ensure the script runs where Spark/Hive configs are available.

### 3) CSV loads but preview shows garbled characters
Try saving the CSV as UTF-8 (with BOM) or UTF-8.
The loader attempts standard read and then `utf-8-sig`.

### 4) “基础数据为空” / empty dataset
Possible reasons:
- `dt` filter removes all rows
- `event_time` parsing fails (unparseable formats)
- chosen columns contain null/empty values that get filtered

Try:
- Remove `dt` filter
- Validate `event_time` format in your source data
- Check that your mapped columns are correct

### 5) Markov Reward is slow or memory-heavy
- Reduce `max_states`
- Run Markov Reward alone (the app already recommends this)
- Ensure your dataset is not excessively large for local Spark/Pandas runs

---

## Interactive Input Mechanism in the Python Code

### GUI Flow (Recommended)
The dynamic selection of dataset/table name and column mapping is implemented in:

- `LogLiftGuiApp` class in RewardCalculatingSys.py

Key interactive points:

- **CSV file selection** via file dialog
- **Spark table name entry** + **Test Connection** to load a DataFrame
- **Column mapping dropdowns** populated from loaded data columns
- **Algorithm checkboxes** + **order list** + **parameter tabs**
- **Start Analysis** runs selected algorithms sequentially and displays results

### CLI Flow (Legacy)
CLI mode uses a text prompt mechanism:

- `ask_text(prompt_text)` reads user input and enforces non-empty values.

CLI is primarily for the original single-target loglift run.

---

## How to Identify Available List/Sheet Names in Spreadsheet Files

If your “spreadsheet” is an **Excel workbook** with multiple sheets (often called lists):

### Option 1: Check in Excel UI
Open the workbook and look at the **sheet tabs** at the bottom. Each tab name is a sheet/list name.

### Option 2: List sheet names with Python (outside this script)

```python
import pandas as pd

path = "your_workbook.xlsx"
xf = pd.ExcelFile(path)
print(xf.sheet_names)
```

Then export the desired sheet to CSV:

```python
df = pd.read_excel(path, sheet_name="YourSheetName")
df.to_csv("YourSheetName.csv", index=False, encoding="utf-8-sig")
```

After exporting, use the app’s **CSV mode** to select that CSV file.

---

## Notes

- The app filters out the “target feature set” itself from result rankings (so you see *other* features associated with the target).
- Results shown in the table are capped to the first 500 rows for responsiveness; exports include exactly what is displayed in the current tab.

