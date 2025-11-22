
import pandas as pd
import numpy as np
from tensorflow import keras
from tfts import AutoModel, AutoConfig

# Load and preprocess your dataset
# df = pd.read_csv('your_dataset.csv')

df = pd.DataFrame({'ds': pd.date_range(start='2020-01-01', periods=730, freq='D'), 'y': range(730)})
ds = np.arange(len(df))
y = df['y'].values

config = AutoConfig.model_config("NBeats")
config.update(
    input_chunk_length=30,
    output_chunk_length=10,
    start_padding_enabled=True,
    nb_blocks_per_stack=2
)

model = AutoModel(model_name="NBeats", config=config)
model.fit(y, epochs=10, verbose=1)

forecast = model.predict(y[-30:])
print('N-BEATS forecast:', forecast)
