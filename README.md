# Bengaluru House Prices: Exploratory Data Analysis & Outlier Detection Pipeline

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458.svg)](https://pandas.pydata.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-013243.svg)](https://numpy.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c.svg)](https://matplotlib.org/)
[![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-4c72b0.svg)](https://seaborn.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626.svg)](https://jupyter.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Bengaluru%20Housing-20BEFF.svg)](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)

---

## Author
**Eberechi Bessie Donalds**  
*Data Science & Exploratory Analytics*

---

## Executive Summary

Real estate market data from major metropolitan centers is notoriously heterogeneous, featuring unstructured text entries, multi-unit area measurements, severe missingness, and structural pricing anomalies. This project performs an end-to-end Exploratory Data Analysis (EDA) and data cleansing pipeline on housing listing data from Bengaluru (Bangalore), India.

Starting from an initial dataset of **13,320 property listings across 9 attributes**, the objective of this analysis is to evaluate data completeness, standardize messy text and unit representations, engineer normalized valuation metrics, and rigorously isolate structural and statistical outliers before downstream predictive modeling. 

Employing a defensive, non-destructive **checkpoint pipeline architecture** (`Checkpoints 0 through 5`), the analysis systematically identifies:
- Substantial data gaps (notably in gated society designations where over 41% of data is missing);
- Non-standard area reporting (such as string ranges `2100 - 2850` and square-meter annotations);
- Physical sanity violations (properties listing 3 bedrooms on 11 sq ft or 8 bedrooms on 600 sq ft);
- Intra-market pricing outliers via location-specific empirical standard deviation bands;
- Bedroom-to-price inversion anomalies where lower-BHK properties were priced higher per square foot than larger units in identical localities.

The pipeline successfully transforms 13,320 raw, noisy entries into a validated, high-integrity dataset of **7,511 listings across 7 standardized columns**, exported ready for robust regression modeling.

---

## Data Source & Limitations

### Data Origin & Credit
The dataset utilized in this project is the **Bengaluru House Price Data**, originally sourced from [Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data) and uploaded by **Amitabha Roy**. 

Credit is gratefully extended to the original uploader for compiling and providing this dataset to the open data science community:
* **Original Kaggle Dataset URL**: [https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)

### Nature of Data & Critical Limitations
* **Real Listing Data (Non-Synthetic)**: This dataset consists of real listing records from the Bengaluru real estate market. It is **not** synthetically generated.
* **Undocumented Collection Methodology**: The raw data was compiled from public property listing aggregators without detailed documentation regarding collection timeframes, web scraping mechanisms, or sampling criteria.
* **Asking Prices vs. Closed Transactions**: Recorded price figures reflect seller **asking prices** at the time of listing, not legally registered or verified final transaction prices from property deed registries.
* **Monetary Units in Lakhs**: All prices in the dataset are denominated in Indian Lakhs (₹ INR), where:
  $$\text{1 Lakh} = 100{,}000\text{ Indian Rupees (INR)}$$
  For example, a price recorded as `39.07` corresponds to ₹3,907,000 INR (~39.07 Lakhs).
* **High Sparsity in Key Columns**: The `society` feature is missing 5,502 entries out of 13,320 (>41.3%), making reliable imputation impractical.
* **Formatting Inconsistencies**: The `total_sqft` column contains a mix of scalar strings, range intervals (e.g., `1133 - 1384`), and non-standard area measurements (e.g., `34.46 Sq. Meter`, `4125 Perch`).
* **Physical & Structural Outliers**: The raw dataset exhibits extreme data entry or structural anomalies, including a 3-bedroom home with 11 sq ft, an 8-bedroom home on 600 sq ft, listings with up to 43 bedrooms, and listings with up to 40 bathrooms.

---

## Repository Structure

```plaintext
Bangalore House-Prices Full EDA/
│
├── Bangalore House-Prices data cleaning and Outlier Detection.ipynb
│   └── Primary Jupyter notebook containing the step-by-step EDA, data cleaning,
│       feature engineering, outlier detection, and scatter plot visualizations.
│
├── house_prices.csv
│   └── Original, uncleaned Kaggle Bengaluru housing dataset (13,320 rows, 9 columns).
│
├── house_prices_data_cleaned.csv
│   └── Final cleaned, outlier-filtered dataset (7,511 rows, 7 columns) ready for modeling.
│
└── README.md
    └── Comprehensive technical documentation of the project.
```

---

## Dataset Overview & Data Dictionary

### Dataset Scale & Dimensions
* **Raw Input Dataset (`house_prices.csv`)**: 13,320 rows × 9 columns (Memory usage: ~936.7 KB)
* **Cleaned Output Dataset (`house_prices_data_cleaned.csv`)**: 7,511 rows × 7 columns (Memory usage: ~410.9 KB)

### Data Dictionary

| Column Name | Raw Dtype | Final Dtype | Null Count (Raw) | Description & Units | Handling & Role in Pipeline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `area_type` | `object` (`str`) | *Dropped* | 0 | Category of area measurement (e.g., *Super built-up Area*, *Plot Area*, *Built-up Area*, *Carpet Area*). | Dropped at Checkpoint 1 due to low predictive value for core valuation. |
| `availability` | `object` (`str`) | *Dropped* | 0 | Possession status or scheduled delivery month (e.g., *Ready To Move*, *19-Dec*). | Dropped at Checkpoint 1 as listing date timeline is non-essential for physical price modeling. |
| `location` | `object` (`str`) | `object` (`str`) | 1 | Neighborhood / locality within Bengaluru (1,215 unique locations). | Single null dropped; primary categorical grouping key for localized price statistics. |
| `size` | `object` (`str`) | `object` (`str`) | 16 | Mixed text describing room count (e.g., `'2 BHK'`, `'4 Bedroom'`, `'1 RK'`). | 16 nulls dropped; parsed to engineer numeric `bhk`; retained for reference. |
| `society` | `object` (`str`) | *Dropped* | 5,502 | Housing society or apartment complex name. | Dropped at Checkpoint 1 due to severe missingness (>41.3% nulls). |
| `total_sqft` | `object` (`str`) | `float64` | 0 | Total area of the property. Mixed formats (numeric strings, ranges, non-sqft units). | Cleaned via midpoint calculation for ranges; incompatible units set to NaN and dropped. |
| `bath` | `float64` | `float64` | 73 | Number of full bathrooms in the listing (range: 1.0 to 40.0). | 73 nulls dropped at Checkpoint 1. Retained as numerical predictor. |
| `balcony` | `float64` | *Dropped* | 609 | Number of balconies attached to the property (range: 0.0 to 3.0). | Dropped at Checkpoint 1 based on domain pruning strategy. |
| `price` | `float64` | `float64` | 0 | Asking price in **Lakhs (₹ INR)** (1 Lakh = 100,000 INR; min: 8.0, max: 3600.0). | Target variable retained across all checkpoints. |
| `bhk` *(Engineered)* | — | `int64` | — | Numeric bedroom count extracted from the leading integer of `size`. | Engineered feature representing bedroom capacity (range: 1 to 16 in cleaned data). |
| `price_per_sqft(100)` *(Engineered)* | — | `float64` | — | Scaled valuation rate: $\frac{\text{price} \times 100}{\text{total\_sqft}}$, expressing **Lakhs per 100 sq ft**. | Engineered feature enabling fair cross-property comparison and outlier filtering. |

### Baseline Summary Statistics (Raw Data)

$$\begin{array}{lrrrrrrr}
\hline
\textbf{Feature} & \textbf{Count} & \textbf{Mean} & \textbf{Std} & \textbf{Min} & \textbf{25\%} & \textbf{50\%} & \textbf{75\%} & \textbf{Max} \\
\hline
\text{bath} & 13{,}247 & 2.69 & 1.34 & 1.00 & 2.00 & 2.00 & 3.00 & 40.00 \\
\text{balcony} & 12{,}711 & 1.58 & 0.82 & 0.00 & 1.00 & 2.00 & 2.00 & 3.00 \\
\text{price (Lakhs)} & 13{,}320 & 112.57 & 148.97 & 8.00 & 50.00 & 72.00 & 120.00 & 3600.00 \\
\hline
\end{array}$$

---

## Methodology & Pipeline Architecture

The data pipeline adopts a non-destructive **multi-checkpoint design pattern**, ensuring that every transformation phase produces an independent snapshot of the DataFrame.

```mermaid
flowchart TD
    A["Raw Dataset (house_prices.csv)<br>13,320 rows × 9 columns"] --> B["Prune 4 Columns: balcony, society, availability, area_type<br>Drop Missing Values (dropna)"]
    B --> C["Checkpoint 1 (house_prices_data_one)<br>13,246 rows × 5 columns"]
    C --> D["Feature Engineering: Extract 'bhk' (int)<br>Clean 'total_sqft': Average ranges & drop non-convertible units (46 NaNs)"]
    D --> E["Checkpoint 2 (house_prices_data_two)<br>13,200 rows × 6 columns"]
    E --> F["Feature Engineering: Compute 'price_per_sqft(100)'<br>Structural Sanity Filter: total_sqft / bhk >= 300 (Drop 744 rows)"]
    F --> G["Checkpoint 3 (house_prices_data_three)<br>12,456 rows × 7 columns"]
    G --> H["Location-based Statistical Filter:<br>Group by 'location' & keep listings within mean ± 1 std of price_per_sqft(100)"]
    H --> I["Checkpoint 4 (house_prices_data_four)<br>9,261 rows × 7 columns"]
    I --> J["Cross-BHK Inversion Filter:<br>Remove higher-BHK listings priced lower than lower-BHK mean per location"]
    J --> K["Checkpoint 5 / Cleaned Dataset (house_prices_data_cleaned.csv)<br>7,511 rows × 7 columns"]
```

### Stage 1: Feature Pruning & Initial Completeness Check (Checkpoint 1)
* **Rationale**: `society` exhibited 5,502 missing values (>41.3%), with no reliable statistical imputation technique available. In alignment with real estate domain practices, `society`, `balcony`, `availability`, and `area_type` were dropped.
* **Action**: Dropped rows with null values across remaining columns (`location`: 1, `size`: 16, `bath`: 73).
* **Result**: DataFrame reduced from 13,320 to **13,246 rows × 5 columns** (74 rows removed).

### Stage 2: Feature Extraction & Area Parsing (Checkpoint 2)
* **BHK Extraction**: Evaluated the 31 unique string combinations in `size` (`'2 BHK'`, `'4 Bedroom'`, `'1 RK'`, etc.). Applied vectorized string splitting (`.str.split(' ').str[0].astype(int)`) to create the numeric feature `bhk`.
* **Total Square Footage Standardization**:
  1. Identified 190 rows containing non-float strings using a custom boolean validator (`is_float`).
  2. Built `convert_sqft_to_num(x)`:
     - For range values (e.g., `'2100 - 2850'`), computed the arithmetic midpoint:
       $$\text{midpoint} = \frac{\text{val}_1 + \text{val}_2}{2}$$
     - For plain numbers, converted directly to `float`.
     - For incompatible units (e.g., `'34.46 Sq. Meter'`), returned `None` (`NaN`).
  3. Dropped the 46 unconvertible `total_sqft` entries using `.dropna(subset=['total_sqft'])`.
* **Result**: Dataset size adjusted to **13,200 rows × 6 columns** (46 rows removed).

### Stage 3: Rate Scaling & Structural Sanity Check (Checkpoint 3)
* **Normalized Price Metric**: Engineered `price_per_sqft(100)` to compare property values independently of gross area:
  $$\text{price\_per\_sqft(100)} = \frac{\text{price} \times 100}{\text{total\_sqft}}$$
  *Note on scaling*: Because `price` is in Lakhs, raw $\frac{\text{price}}{\text{total\_sqft}}$ yields tiny decimals (e.g., 0.037 Lakhs/sqft). Multiplying by 100 rescales the value to **Lakhs per 100 sq ft** (e.g., 3.70), facilitating intuitive analysis and standard deviation operations.
* **Structural Bedroom-to-Area Threshold**:
  - Imposed a real estate sanity baseline of **300 sq ft per bedroom**.
  - Identified 744 listings (5.6% of the dataset) violating this threshold (e.g., 6 bedrooms in 1,020 sq ft, 8 bedrooms in 600 sq ft, or whole apartments listed at 11 sq ft).
  - Filtered to retain strictly:
    $$\frac{\text{total\_sqft}}{\text{bhk}} \ge 300$$
* **Result**: Dataset reduced to **12,456 rows × 7 columns** (744 outlier rows removed).

### Stage 4: Location-Based Statistical Filtering (Checkpoint 4)
* **Contextual Variation**: Bengaluru real estate pricing varies drastically across its 1,215 unique micro-markets (e.g., Whitefield tech corridor vs. peripheral suburbs). Applying a single global threshold would penalize high-value hubs and admit low-value noise.
* **Empirical Rule Filter**: Implemented `remove_pps_outliers(df)`:
  1. Grouped listings by `location`.
  2. For each location with multiple records, computed local mean ($\mu$) and standard deviation ($\sigma$) of `price_per_sqft(100)`.
  3. Kept only listings falling within one standard deviation:
     $$\mu - \sigma < \text{price\_per\_sqft(100)} \le \mu + \sigma$$
* **Result**: Dataset filtered to **9,261 rows × 7 columns** (3,195 rows removed).

### Stage 5: Inter-BHK Pricing Inversion Detection (Checkpoint 5)
* **Market Anomaly Identification**: Visual inspection using scatter plots (`total_sqft` vs `price` grouped by BHK in specific localities like Rajaji Nagar) revealed anomalies where 2-BHK properties were priced higher per square foot than 3-BHK properties of equivalent footprint in the same neighborhood.
* **Inversion Removal Algorithm**: Developed `remove_bhk_outliers(df)`:
  1. Grouped listings by `location` and `bhk`.
  2. Calculated mean, standard deviation, and count for each BHK class within that location.
  3. Where a lower bedroom tier (e.g., $\text{bhk}-1$) had sufficient sample size ($>5$ listings), any higher-tier property ($\text{bhk}$) whose `price_per_sqft(100)` fell strictly below the lower tier's mean was flagged and removed.
* **Result**: Cleaned dataset finalized at **7,511 rows × 7 columns** (1,750 inversion anomalies removed).
* **Export**: Persisted to [`house_prices_data_cleaned.csv`](file:///c:/Users/Eberechi%20B.%20Donalds/Documents/DATA%20SCIENCE%20PROJECTS/Bangalore%20House-Prices%20Full%20EDA/house_prices_data_cleaned.csv).

---

## Key Findings & Quantitative Insights

### Data Reduction Waterfall
The sequential filtering methodology progressively eliminated noise while preserving statistical integrity:

| Pipeline Stage | Rows Remaining | Rows Removed | % of Original Retained | Primary Cause of Removal |
| :--- | :---: | :---: | :---: | :--- |
| **0. Raw Input** | 13,320 | — | 100.0% | Initial raw Kaggle dataset |
| **1. Checkpoint 1 (Null Pruning)** | 13,246 | 74 | 99.4% | Missing `location` (1), `size` (16), or `bath` (73) |
| **2. Checkpoint 2 (Sqft Cleaning)** | 13,200 | 46 | 99.1% | Non-standard/unconvertible area units |
| **3. Checkpoint 3 (Structural Sanity)** | 12,456 | 744 | 93.5% | Implausibly small area per room ($<300$ sq ft/BHK) |
| **4. Checkpoint 4 (Location $\mu \pm 1\sigma$)**| 9,261 | 3,195 | 69.5% | Localized price-per-sqft distribution outliers |
| **5. Checkpoint 5 (BHK Price Inversion)**| 7,511 | 1,750 | **56.4%** | Cross-bedroom pricing inversions within same locality |

### Analytical Insights
1. **Pervasive Data Entry Noise**: Over 5.6% of properties exhibited severe structural sanity failures (e.g., 3-bedroom houses with 11 sq ft, or 8 bedrooms packed into 600 sq ft). These instances would severely distort gradient-based regression models if unaddressed.
2. **Extreme Extreme Values in Raw Data**: The raw dataset contained properties with up to 43 bedrooms and 40 bathrooms, along with prices extending to ₹3,600 Lakhs (₹36 Crore), requiring aggressive contextual bounds.
3. **High Location Fragmentation**: With 1,215 unique location strings, localized statistics proved vital. Global mean filtering would have systematically misclassified standard luxury homes in premium localities (e.g., Rajaji Nagar, Whitefield) as false-positive outliers.
4. **Resolution of Pricing Inversions**: Scatter plot analysis validated that after applying `remove_bhk_outliers`, the abnormal overlap where smaller bedroom apartments cost more per unit area than larger apartments in identical neighborhoods was eliminated.

---

## Tech Stack

* **Language**: Python 3
* **Data Manipulation**:
  * [Pandas](https://pandas.pydata.org/) – Dataframe transformations, string accessors (`.str.split`), `.groupby()` aggregations, pipeline checkpoints.
  * [NumPy](https://numpy.org/) – Vectorized mathematical computations, boolean masking, standard deviation and mean calculations.
  * [Python Standard Library `statistics`](https://docs.python.org/3/library/statistics.html) – Descriptive statistical benchmarks.
* **Data Visualization**:
  * [Matplotlib](https://matplotlib.org/) (`pyplot`, `rcParams`) – Scatter charts, custom figure sizing, multi-category layout diagnostics.
  * [Seaborn](https://seaborn.pydata.org/) – Statistical graphics and exploratory distribution aesthetics.
  * [IPython Display](https://ipython.readthedocs.io/) – In-notebook image rendering.
* **Environment**:
  * [Jupyter Notebook](https://jupyter.org/) – Interactive execution and exploratory workflow.

---

## How to Run

### 1. Prerequisites
Ensure you have Python 3.8+ installed on your system along with `pip` or `conda`.

### 2. Clone / Setup the Repository
```bash
git clone <repository-url>
cd "Bangalore House-Prices Full EDA"
```

### 3. Install Required Dependencies
Install the required packages using `pip`:
```bash
pip install pandas numpy matplotlib seaborn jupyter
```

### 4. Execute the Jupyter Notebook
Launch Jupyter Notebook in your environment:
```bash
jupyter notebook
```
Open [`Bangalore House-Prices data cleaning and Outlier Detection.ipynb`](file:///c:/Users/Eberechi%20B.%20Donalds/Documents/DATA%20SCIENCE%20PROJECTS/Bangalore%20House-Prices%20Full%20EDA/Bangalore%20House-Prices%20data%20cleaning%20and%20Outlier%20Detection.ipynb) and run all cells sequentially from top to bottom.

### 5. Verify Generated Outputs
Upon running the final cell, the notebook writes the cleaned dataset:
```python
house_prices_data_five.to_csv('house_prices_data_cleaned.csv', index=False)
```
Verify that `house_prices_data_cleaned.csv` is created in the working directory containing **7,511 rows and 7 columns**.

---

## Author Information

* **Author**: Eberechi Bessie Donalds
* **Role**: Data Science & Analytics Specialist
* **Project**: Bengaluru House Prices Full Exploratory Data Analysis & Outlier Pipeline
