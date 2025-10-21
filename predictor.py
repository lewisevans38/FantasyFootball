import pandas as pd
import numpy as np
import os
import pickle
from model_train import create_feature_target_set
import re

filepath = "data/2025 players/{}/gw.csv"


df_predicted_results = pd.DataFrame(columns=['Week +1 Results', 'Week +2 Results', 'Week+3 Results'])

print("Prepare for Da Pickle")
model = pickle.load(open('models/random_forest.pickle', "rb"))
print("We have done da Pickle")


for player_filepath in (os.listdir('data/2025 players')):
    df = pd.read_csv(filepath.format(player_filepath))

    if len(df) <6:
        continue

    feature_set, target_set = create_feature_target_set(df)

    player_name = re.split("_\d+", player_filepath)[0]
    
    preds = model.predict(feature_set[-1,:].reshape(1,len(feature_set[0])))
    print(player_name)
    
    df_predicted_results.loc[player_name] = preds.squeeze()
    
df_predicted_results['Predicted Points'] = df_predicted_results.sum(axis=1)
df_predicted_results.to_csv("Predicted Results.csv")

print("Done")