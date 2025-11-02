import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import os
import matplotlib.pyplot as plt
import pickle

shared_feature = list(pd.read_csv("Shared Feature.csv"))
# Create Feature Set


# Helper Functions to add fixtures into the pipeline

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

        df_next_games = df_fixtures#[df_fixtures['event']>current_round]
        condition = (df_next_games['team_a']==team_id) | (df_next_games['team_h']==team_id)
        df_next_games = df_next_games[condition]
        df_next_games['Opposition'] = (df_next_games.apply(lambda row: calc_opposition(row,team_id), axis=1))
        
        return df_next_games.loc[df_next_games['event']== current_round+timesteps, 'Opposition'].item()
        
    except:

        return 3



def create_feature_target_set(df,df_fixtures, shared_feature = shared_feature, timesteps = 5):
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


def train_model(model, feature_set, target_set):
    '''
    Takes a model and trains it on another players data.
    '''
    
    model.fit(feature_set, target_set)

    training_prediction_error = np.abs(target_set -  model.predict(feature_set))

    return model, np.mean(training_prediction_error)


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


def evaluate_model(model, df_fixture, test_set, experiment_name, filepath, shared_feature = shared_feature ,model_save = False):
    '''
    Inputs:
    Model -> The Random Forest Model for inputs
    Test Set -> Players in the test set
    Experiment Name -> Name of the Experiment, to be solved in a results folder
    Model Save -> Boolean to see if results will be saved.


    Output: If Model Save = True, saves test set results, along with model metrics like n_estimators, n_timesteps  etc

    '''

    test_errors = []

    for player_filepath in test_set:

        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            test_errors.append(0)
            continue

        feature_set, target_set = create_feature_target_set(df,df_fixtures, shared_feature)
        prediction_error = np.mean(np.abs(target_set - model.predict(feature_set)))
        test_errors.append(prediction_error)

    
    df_results = pd.DataFrame(test_errors, columns = ['Averaged Loss'], index = test_set)

    if model_save:
        print("Saving " + experiment_name)
        
        folder_filepath = "experiments/{}".format(experiment_name)
        
        # Create os list

        try:
            os.mkdir(folder_filepath)

        except FileExistsError:
            print("File Already Exists, Overwriting Results")


        # Saving Test Results
        df_results.to_csv(folder_filepath+ "/Test Results.csv")
        
        # Saving Model

        pickle.dump(model, open(folder_filepath + "/random_forest.pickle", "wb"))


    print("Train Complete")




if __name__ == '__main__':

    n_esimators = 80
    
    print("Initialising Model")



    model = RandomForestRegressor(n_estimators = n_esimators)

    training_errors = []

    
    ## 2024 data
    print("Loading in 2024 Data")
    filepath = "data/2024 players/{}/gw.csv"
    fixture_filepath = "data/fixtures/fixtures_24.csv"

    df_fixtures = pd.read_csv(fixture_filepath)

    train_set, test_set = create_train_test_set('data/2024 players')

    for idx, player_filepath in enumerate(train_set):
        

        if idx %50==0:
            print("{}% Through".format(round((idx/len(train_set))*100,1)))
        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            continue

        feature_set, target_set = create_feature_target_set(df, shared_feature)
        model, error = train_model(model, feature_set, target_set)
        training_errors.append(error)   


    print("Train Loop is Complete, the average absolute training error is {}".format(np.mean(training_errors)))

    test_errors = []
    
    for player_filepath in test_set:


        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            continue

        feature_set, target_set = create_feature_target_set(df, df_fixtures, shared_feature)

        prediction_error = np.mean(np.abs(target_set - model.predict(feature_set)))


        test_errors.append(prediction_error)

    print("Test Loop is Complete, the average absolute training error is {}".format(np.mean(test_errors)))


    
    evaluate_model(model, df_fixtures, test_set, filepath= filepath, experiment_name = "2nd Nov, Random Forest {} estimators".format(n_esimators), model_save=True )

