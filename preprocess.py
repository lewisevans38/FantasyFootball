'''
Load in FPL data with high performance and sort the data into numpy arrays

'''

import pandas as pd
import numpy as np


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
    try:
        # Take the id of the current fixture
        fixture_id = row['fixture']
        current_round = row['round']
        # Locate the player's team-id
        if row['was_home']:
            team_id = df_fixtures.loc[df_fixtures['id'] == fixture_id, 'team_h'].item()
        else:
            team_id = df_fixtures[df_fixtures['id'] == fixture_id]['team_a'].item()

        condition = (df_fixtures['team_a']==team_id) | (df_next_games['team_h']==team_id)
        df_next_games = df_next_games[condition]
        df_next_games['Opposition'] = (df_next_games.apply(lambda row: calc_opposition(row,team_id), axis=1))
        
        return df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'].item()
        
    except: 
        return 3


def create_feature_target_set(df,df_fixtures, timesteps = 5):
    '''
    Creatue Feature and Target arrays for an inputted player dataframe.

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
