# Demand Forecasting — Household Energy Consumption
### UCI Electric Power Consumption | Python | Time Series

#### Problem Statement
Analyze household electric power consumption data recorded at one-minute intervals to forecast future energy demand. Compare traditional statistical models (ARIMA, SARIMA), a modern forecasting library (Prophet), and a machine learning approach (LightGBM) to identify the best performing forecasting method using time-based evaluation.

#### Dataset
- Dataset source - https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- This dataset contains UCI Individual Household Electric Power Consumption Records 2,075,259 rows at 1-minute intervals
- Period: December 2006 – November 2010 (47 months)
- Target VariableGlobal_active_power (kilowatts)
- Missing Values~1.25% — handled via forward fill

#### Project Architecture
![Project Architecture](forecasting_pipeline.png)

#### Tech Stack - Pandas, numpy, matplotlib, seaborn, statsmodels (ARIMA, SARIMAX), prophet, lightgbm,s ikit-learn

#### Key Design Decisions
1. Why hourly resampling
ARIMA and SARIMA are computationally infeasible on 2M rows at 1-minute frequency. Hourly resampling reduces to ~35,000 rows while preserving the daily seasonality pattern that is the core signal in this dataset.
2. Why forward fill for missing values
Energy consumption is a continuous physical process. A missing reading means the meter failed to record — not that consumption was zero. Forward fill uses the last known reading as the best estimate for a short gap, which is more accurate than mean imputation (which ignores time-of-day patterns) or zero fill (physically incorrect).
3. Why time-based split not random
A random split would allow future data points to appear in the training set, training the model on information it could not have at prediction time — a form of data leakage specific to time series.
4. Why d=0 despite visible seasonal pattern
ADF test confirmed stationarity (p<0.05). The seasonal rise and fall is a repeating cycle (series always returns to its mean), not a permanent drift. ADF tests for permanent drift (unit root) — a series with seasonal oscillation but no drift is stationary by definition.
5. Why LightGBM for time series
LightGBM treats time series as a supervised ML problem by engineering lag and calendar features. This approach captures non-linear relationships between features and target that ARIMA/SARIMA cannot model, while being significantly faster to train than LSTM/deep learning approaches.
6. Why Global_active_power as target
Active power is the total real energy consumed and billed — it represents 100% of household demand. Sub-metering columns capture only ~48% of total consumption. Voltage and current intensity measure electrical properties rather than demand directly.


#### How to Run
1. Clone the repository
git clone https://github.com/bhavaniponnuri/demand-forecasting.git
cd demand-forecasting

2. Install dependencies
pip install pandas numpy matplotlib seaborn statsmodels prophet lightgbm scikit-learn

3. Download dataset
Download household_power_consumption.txt from UCI repository link above
Place it in the project root directory

4. Run notebook
jupyter notebook demand_forecasting.ipynb
