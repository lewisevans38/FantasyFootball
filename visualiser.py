'''
This script aims to present model results within a plotly dash app.
The idea is that within a web-app, I can look at model metrics, and model performance for different players.

Open decision on whether to include recommended decisions in here, or whether that should be a separate app.        

'''
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json


### Good things to show in the Visualiser:


# Evaluating Model Performance: It would be good to see the whole path for each player agaisnt historic performance
# Plot Prediction agaisnt historic performance for test set


def plot_historic_performance(experiment_name, *player_names):
    '''
    Take filepath and plot performance against historic performance.
    '''

    filepath = "experiments/{}".format(experiment_name)
    
    with open(filepath +"/Historic Scores.json") as f:

        dict_player_values = json.load(f)


    plt.figure(figsize=(15,10))

    for player in player_names:
        
        plt.plot(dict_player_values[player]['Actual Scores'], label = player + " Actual")
        plt.plot(dict_player_values[player]['Predicted Scores'], '--',label = player + " Predicted")
        

    plt.legend()
    plt.show()

if __name__ == "__main__":

    experiment_name = "2nd Nov, Random Forest 50 estimators"


    plot_historic_performance(experiment_name, "Bruno_Borges Fernandes_366" , "Danny_Welbeck_148")








    pass




