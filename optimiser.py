'''
This is the optimiser code. 
The purpose of this code is to initialise the player metadata behind FPL and then perform optimisation on the signal.

Goal of Optimiser:

Out of all players, find n players to buy/sell such that the expected performance of the players is maximised and no 
constraints are broken.


'''
import os
import pandas as pd
import numpy as np


## Initialise Metadata
def update_data():
    '''
    Function to initialise data and update for weekly data.
    Returns a metadata dataframe with weekly player scores and most recent costs.
    
    '''
    ## Read in data and store in to dictionary

    df_2025 = pd.read_csv("data/cleaned player data/Cleaned Player 2025-26.csv")

    ### Creating the Current DataFrame

    df_2025['full_name'] = df_2025['first_name'] + " " + df_2025['second_name']
    target_current_cols = ['full_name', 'total_points', 'element_type', 'now_cost']
    df_metadata = df_2025.filter(target_current_cols)

    df_metadata['now_cost'] = df_metadata['now_cost']/10 # to make values per million

    df_metadata = df_metadata.set_index('full_name')

    ## Store Weekly Data

    # Build the player Tensor
    folder_path = 'data/weekly data/'

    for idx , file in enumerate(os.listdir(folder_path)):
        

        # Read in Weekly Dataframe and update metadata file
        df = pd.read_csv(folder_path + file).set_index('name')
        
        df_metadata['Week '+str(idx+1) + " Score"] = df['total_points']


    most_recent_filepath = "data/weekly data/gw{}.csv".format(idx+1)
    df_current_value = pd.read_csv(most_recent_filepath).set_index('name')['value']
    df_current_value = df_current_value/10
    df_metadata['now_cost'] = df_current_value

    return df_metadata


def run_optimiser(df_metadata, df_signal, current_team_list, current_budget):
    '''
    Takes current prediction dataframe along with the metadata dataframe, current teamlist and number
    and return a dataframe of the best value for buys and sells, with top 5 sale/buys to make


    '''

    df_recommendation = pd.DataFrame(columns=['Player to Buy', 'Score Delta'])

    df_metadata['Predicted Points'] = df_signal['Predicted Points']


    # The optimiser is much simpler than I originally thought.

    # Loop through each player in current team and choose a player that has the same position
    index = [idx for idx in df_metadata.index if idx not in current_team_list]
    #df_metadata = df_metadata.loc[index]    
    for player in current_team_list:

        player_position = df_metadata.loc[player,'element_type']
        current_predicted_points = df_metadata.loc[player, 'Predicted Points']

        value_of_sell = df_metadata.loc[player,'now_cost'].item() + current_budget

        df_options = df_metadata.loc[index]
        df_options = df_options[df_options['element_type']==player_position]
        
        df_options = df_options[df_options['now_cost'] < value_of_sell - 0.1].sort_values(by = 'Predicted Points', ascending = False).iloc[0]
        
        player_to_buy = df_options.name
        score_delta = df_options['Predicted Points'] - current_predicted_points
    
        df_recommendation.loc[player, 'Player to Buy'] = player_to_buy
        df_recommendation.loc[player, 'Score Delta'] = score_delta

    return df_recommendation.sort_values(by = 'Score Delta', ascending= False)

def recommend_captain(df_signal, current_team_list):

    df_current_team = df_signal.loc[current_team_list]['Week +1 Results']


    return df_current_team.sort_values(ascending=False)


def recommend_starting_11(df_signal, df_metadata, current_team_list):


    df_metadata['Week +1 Results'] = df_signal['Week +1 Results']
    df_metadata = df_metadata.loc[current_team_list]
    df_metadata = df_metadata.sort_values(by='Week +1 Results',ascending = False)

    df_starting_XI = pd.DataFrame()

    # Choose two strikers
    
    fwds = list(df_metadata[df_metadata['element_type']=='FWD']['element_type'].iloc[:2].index)
    print("Recommended Strikers are:",fwds)
    print("############")
    # Choose 4 Midfielders

    mids = list(df_metadata[df_metadata['element_type']=='MID'].iloc[:4].index)

    # Choose 4 Defenders
    print("Recommended Mids are:",mids)
    print("############")

    defs = list(df_metadata[df_metadata['element_type']=='DEF'].iloc[:4].index)
    print("Recommended Defenders are:", defs)
    print("############")
    
    
    # Choose 1 GK
    
    gks = df_metadata[df_metadata['element_type']=='GK'].iloc[:1].index
    print("Recommended Keeper is:", list(gks))
    print("############")




if __name__ == '__main__':

    print("Loading Metadata")
    df_metadata = update_data()

    df_signal = pd.read_csv("predicted_results/Predicted Results using Random Forest 21stOct.csv", index_col = 0)#.rename(columns={'Sum': 'Predicted Points'})
    df_signal.index.name = 'Name'
    df_signal.index = [idx.replace("_"," ") for idx in df_signal.index]

    current_team_list = list(pd.read_csv("Current Team.csv")['Current Team'])
    
    
    print("Calculating Recommended Transfers")
    
    df_recommendation = run_optimiser(df_metadata, df_signal, current_team_list, current_budget = 0.7)

    print(df_recommendation)
    print("############")
    print("############")
    print("############")
    print("Recommended Captain:", recommend_captain(df_signal, current_team_list).index[0])
    print("############")
    print("############")
    print("############")
    print("Recommended Starting Eleven")
    recommend_starting_11(df_signal, df_metadata, current_team_list)


