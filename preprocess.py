'''
Load in FPL data with high performance and sort the data into numpy arrays

'''
import os
import pandas as pd
import numpy as np
## Initialise Metadata
def load_data(filepath):
    '''
    Function Responsible for loading in weekly performance of players
    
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




def create_train_test_set(filepath):
    '''
    Take the folder directory and create a train and test set.
    '''

    train_set = []
    test_set = []


    for idx, player_filepath in enumerate(os.listdir(filepath)):

        if idx%10==0:
            test_set.append(player_filepath)
        else:
            train_set.append(player_filepath) 
        
    return train_set, test_set



def calc_opposition(row, team_id):

    if row['team_h'] == team_id:
        return row['team_h_difficulty']
    elif row['team_a']== team_id:
        return row['team_a_difficulty']
    else:
        print("Crash Out")


def add_next_x_fixtures(df_fixtures, row, timesteps):
    '''
    Function that adds next three week's fixtures
    '''
    
    # Take the id of the current fixture
    fixture_id = row['fixture']
    current_round = row['round']
    # Locate the player's team-id
    if row['was_home']:
        team_id = df_fixtures.loc[df_fixtures['id'] == fixture_id, 'team_h'].item()
    else:
        team_id = df_fixtures[df_fixtures['id'] == fixture_id]['team_a'].item()

    condition = (df_fixtures['team_a']==team_id) | (df_fixtures['team_h']==team_id)
    df_next_games = df_fixtures[condition]
    df_next_games['Opposition'] = (df_next_games.apply(lambda row: calc_opposition(row,team_id), axis=1))
    

    # Common Errors are:
    # Missing Game Weeks due to canceled games
    # More than one game in a game week
    

    if df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'].empty:
        return 15
    if len(df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'])>1:
        return min(df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'])
    

    return df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'].item()
        


def create_feature_target_set(df,df_fixtures, timesteps = 5):
    '''
    Create Feature and Target arrays for an inputted player dataframe.

    '''


    # Add fixtures to the pipeline


    df['Week +1 Fixture'] = df.apply(lambda row: add_next_x_fixtures(df_fixtures, row, timesteps=1), axis =1)
    df['Week +2 Fixture'] = df.apply(lambda row: add_next_x_fixtures(df_fixtures, row, timesteps=2), axis =1)
    df['Week +3 Fixture'] = df.apply(lambda row: add_next_x_fixtures(df_fixtures, row, timesteps=3), axis =1)


    df = df.drop(columns = ['kickoff_time'])
    df['Week+1 Target Points'] = df['total_points'].shift(-1)
    df['Week+2 Target Points'] = df['total_points'].shift(-2)
    df['Week+3 Target Points'] = df['total_points'].shift(-3)
    df = df.fillna(df.mean())
    
    
    feature_cols = [column for column in df.columns if column not in ['Week+1 Target Points', 'Week+2 Target Points','Week+3 Target Points', 'kickoff_time',
                                                                      'mng_clean_sheets','mng_goals_scored','mng_loss','mng_underdog_draw','mng_underdog_win','mng_win',
                                                                      'mng_draw','defensive_contribution','clearances_blocks_interceptions','tackles','recoveries', 'modified']]
    
    target_cols = ['Week+1 Target Points', 'Week+2 Target Points','Week+3 Target Points']

    feature_set = []
    target_set = []

    for x in range(timesteps,len(df)):
        
        feature_set.append(df.loc[x-(timesteps-1):x,feature_cols].to_numpy())
        target_set.append(df.loc[x,target_cols].to_numpy())


    feature_set = np.array(feature_set)
    target_set = np.array(target_set)

    reshaped_feature_set = feature_set.reshape(len(df)-timesteps,timesteps*len(feature_cols))
    reshaped_target_set = target_set.reshape(len(df)-timesteps,len(target_cols))


    return reshaped_feature_set, reshaped_target_set















if __name__ == '__main__':


    pass
