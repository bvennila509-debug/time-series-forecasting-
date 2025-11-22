
from prophet import Prophet
import pandas as pd

# Load your dataset
# df = pd.read_csv('your_dataset.csv')
# df should have columns 'ds' (date) and 'y' (value)

# Example synthetic data
df = pd.DataFrame({'ds': pd.date_range(start='2020-01-01', periods=730, freq='D'), 'y': range(730)})

model = Prophet()
model.fit(df)

future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_csv('prophet_forecast.csv', index=False)

model.plot(forecast)
