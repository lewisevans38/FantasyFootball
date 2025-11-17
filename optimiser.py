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
import pulp
from collections import Counter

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
    df_metadata["team"] = df['team']



    return df_metadata


def run_optimiser(df_metadata, df_signal, current_team_list, current_budget):
    '''
    Takes current prediction dataframe along with the metadata dataframe, current teamlist and number
    and return a dataframe of the best value for buys and sells, with top 5 sale/buys to make


    '''

    df_recommendation = pd.DataFrame(columns=['Player to Buy', 'Score Delta'])
    df_metadata['Predicted Points'] = df_signal['Predicted Points']

    # Loop through each player in current team and choose a player that has the same position
    index = [idx for idx in df_metadata.index if idx not in current_team_list]

    # Work out number of players in team, and check that they arent higher than they should be

    team_list = df_metadata.loc[current_team_list, 'team']

    # Count Team Occurences 
    counted_teams = Counter(team_list)
    team_list = [team for team, num in counted_teams.items() if num >= 3]



    for player in current_team_list:

        player_position = df_metadata.loc[player,'element_type']
        current_predicted_points = df_metadata.loc[player, 'Predicted Points']
        value_of_sell = df_metadata.loc[player,'now_cost'].item() + current_budget
        player_team = df_metadata.loc[player, 'team']

        df_options = df_metadata.loc[index]
        df_options = df_options[df_options['element_type']==player_position]
        
        # Take the list of all the teams that are not in the team list and 

        filtered_list = [team for team in team_list if team != player_team]

        if filtered_list:
            df_options = df_options[~(df_options['team'].isin(filtered_list))]
        df_options = df_options[df_options['now_cost'] < value_of_sell - 0.1].sort_values(by = 'Predicted Points', ascending = False).iloc[0]            


        player_to_buy = df_options.name
        score_delta = df_options['Predicted Points'] - current_predicted_points
    
        df_recommendation.loc[player, 'Player to Buy'] = player_to_buy
        df_recommendation.loc[player, 'Score Delta'] = score_delta

    return df_recommendation.sort_values(by = 'Score Delta', ascending= False)

def recommend_captain(df_signal, current_team_list):

    df_current_team = df_signal.loc[current_team_list]['Week +1 Results']


    return df_current_team.sort_values(ascending=False)


def recommend_starting_11(df_metadata, df_signal, current_team_list):


    df_metadata['Week +1 Results'] = df_signal['Week +1 Results']
    df_metadata = df_metadata.loc[current_team_list]
    df_metadata = df_metadata.sort_values(by='Week +1 Results',ascending = False)

    starting_XI =[]

    
    # Choose one forward
    
    fwds = list(df_metadata[df_metadata['element_type']=='FWD']['element_type'].iloc[:1].index)
    starting_XI = starting_XI + fwds + []

    # Choose 2 Midfielders

    mids = list(df_metadata[df_metadata['element_type']=='MID'].iloc[:2].index)
    starting_XI = starting_XI + mids + []

    # Choose 3 Defenders

    defs = list(df_metadata[df_metadata['element_type']=='DEF'].iloc[:3].index)
    starting_XI = starting_XI + defs + []
    
    # Choose 1 GK
    
    gks = (df_metadata[df_metadata['element_type']=='GK'].iloc[0].name)
    starting_XI = starting_XI + [gks]



    #After doing the mandatory picks, there are 4 players left to select

    last_4 = df_metadata[(~(df_metadata.index.isin(starting_XI)))]
    last_4 = (last_4[last_4['element_type'] != 'GK']).sort_values(by='Week +1 Results',ascending = False).iloc[:4].index
    
    starting_XI = starting_XI + list(last_4) + []

    print(df_metadata.loc[starting_XI,'element_type'].sort_values())

def calculate_wildcard(df_metadata, df_signal, budget):
    '''
    Solves a Knapsack Optimisation Problem to select the best 15 players
    '''

    df_metadata['Predicted Score'] = df_signal['Predicted Points']
    df_metadata = df_metadata.filter(['element_type','now_cost','team','Predicted Score']).dropna().drop_duplicates()

    player_ids = [i for i in range(len(df_metadata))]
    player_points = list(df_metadata['Predicted Score'])
    player_cost = list(df_metadata['now_cost'])
    player_team = list(df_metadata['team'])


    player_type = list(df_metadata['element_type'])

    print("Starting Optimisation")
    problem = pulp.LpProblem("FantasyFootball", pulp.LpMaximize)
    
    player_names = pulp.LpVariable.dicts("Select", range(len(player_type)), 0,1,cat = pulp.LpInteger)
    


    problem += pulp.lpSum([player_points[i] * player_names[player_ids[i]] for i in range(len(player_ids))])
    problem += sum([player_cost[i]* player_names[player_ids[i]] for i in range(len(player_ids))])  <= budget
  
    # Select 2 gks  
    problem += sum([player_names[player_ids[i]] for i in range(len(player_ids))\
                            if player_type[i] == 'GK']) == int(2)
    
    # Select 5 Defenders

    problem += sum([player_names[player_ids[i]] for i in range(len(player_ids))\
                        if player_type[i] == 'DEF']) == int(5)
    
    # Select 5 Mids

    problem += sum([ player_names[player_ids[i]] for i in range(len(player_ids))\
                    if player_type[i] == 'MID']) == int(5)
    
    # Select 3 Forwards

    problem += sum([ player_names[player_ids[i]] for i in range(len(player_ids))\
                  if player_type[i] == 'FWD']) == int(3)

    
    # Select no more than three from one team

    # Ensure only 15 are selected

    problem += sum([player_names[player_ids[i]] for i in range(len(player_ids))]) == int(15)
    
    for team in set(player_team):
        problem += sum( player_names[player_ids[i]] for i in range(len(player_ids)) if player_team[i] == team)  <= 3




    print("Solving")
    problem.solve()

    recommended_team_list = []
    for i in range(len(player_ids)):
        if pulp.value(player_names[i])==1:
            recommended_team_list.append(df_metadata.index[i])


    assert len(recommended_team_list)==15, "Crash Out"

    return recommended_team_list
    


if __name__ == '__main__':

    print("Loading Metadata")
    df_metadata = update_data()

    df_signal = pd.read_csv("predicted_results\Predicted Results 17th Nov.csv", index_col = 0)#.rename(columns={'Sum': 'Predicted Points'})
    df_signal.index.name = 'Name'
    df_signal.index = [idx.replace("_"," ") for idx in df_signal.index]

    current_team_list = list(pd.read_csv("Current Team.csv")['Current Team'])
     
    print("Calculating Recommended Transfers")
    
    df_recommendation = run_optimiser(df_metadata, df_signal, current_team_list, current_budget = 2.9)

    print(df_recommendation)
    print("############")
    print("############")
    print("############")
    print("Recommended Captain:", recommend_captain(df_signal, current_team_list).index[0])
    print("############")
    print("############")
    print("############")
    print("Recommended Starting Eleven")
    recommend_starting_11(df_metadata, df_signal, current_team_list)
    

    print("############")
    print("############")
    print("############")
    print("############")
    print("############")
    print("############")

    print("Recommended Wildcard")
    recommended_team_list = calculate_wildcard(df_metadata, df_signal, 99)
    df = pd.DataFrame(df_signal.loc[recommended_team_list,'Predicted Points'],index = recommended_team_list)

    df['Team'] = df_metadata.loc[recommended_team_list,'team']
    df['Cost'] = df_metadata.loc[recommended_team_list,'now_cost']
    df['Position'] = df_metadata.loc[recommended_team_list,'element_type']
    

    #pd.DataFrame(df.index, columns=['Current Team']).set_index('Current Team').to_csv("Recommended Wildcard Team Mark2.csv")
    
    df.loc['Total'] = df.sum(axis=0)
    df.loc['Total','Team'] = '-'
    df.loc['Total','Position'] = '-'
    print(df)
 