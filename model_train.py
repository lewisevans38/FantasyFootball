import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import os
import matplotlib.pyplot as plt
import pickle

shared_feature = list(pd.read_csv("Shared Feature.csv"))
# Create Feature Set

def create_feature_target_set(df,shared_feature, timesteps = 5):
    '''
    Creatue Feature and Target arrays for an inputted player dataframe.

    '''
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


def evaluate_model(model, test_set, experiment_name, filepath, shared_feature = shared_feature ,model_save = False):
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

        feature_set, target_set = create_feature_target_set(df, shared_feature)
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

    # Plot results
    test_errors = np.array(test_errors)

    p_5 = np.percentile(test_errors, 5)
    p_50 = np.percentile(test_errors, 50)
    p_75 = np.percentile(test_errors, 95)
    average_error = np.mean(test_errors)


    print("The Average Error is", average_error)


    figure, axs = plt.subplots(1,1, figsize = (20,10))
    axs.bar(['P5', 'P50', 'P95', 'EV'], [p_5,p_50,p_75, average_error], width = 0.2)

    figure.suptitle(experiment_name)
    plt.show()





if __name__ == '__main__':


    model = RandomForestRegressor(n_estimators=500)

    training_errors = []
    
    filepath = "data/2023 players/{}/gw.csv"

    train_set, test_set = create_train_test_set('data/2023 players')

    for player_filepath in train_set:

        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            continue

        feature_set, target_set = create_feature_target_set(df, shared_feature)
        model, error = train_model(model, feature_set, target_set)
        training_errors.append(error)   


    filepath = "data/2024 players/{}/gw.csv"

    train_set, test_set = create_train_test_set('data/2024 players')

    for player_filepath in train_set:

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

        feature_set, target_set = create_feature_target_set(df, shared_feature)

        prediction_error = np.mean(np.abs(target_set - model.predict(feature_set)))


        test_errors.append(prediction_error)

    
    print("Test Loop is Complete, the average absolute training error is {}".format(np.mean(test_errors)))


    
    evaluate_model(model, test_set, filepath= filepath, experiment_name = "Oct22, Random Forest 500 estimators, 2023-24 data", model_save=True )





    '''
    ### Visualise Results
    figure, axs = plt.subplots(1,2, figsize = (20,10))

    axs[1].bar(['Train Error', 'Test Error'], [np.mean(training_errors), np.mean(test_errors)])


    ## Testing on Erling Haaland
    filepath = "data/2025 players/{}/gw.csv"
    df = pd.read_csv(filepath.format("Erling_Haaland_430"))


    actual_performance = df['total_points'].shift(-1).fillna(0).to_numpy()[5:]
    feature_set, target_set = create_feature_target_set(df)

    preds = model.predict(feature_set)[:,0] # Take Week 1 Prediction

    axs[0].plot(actual_performance, color = 'g', label = 'Actual Performance')
    axs[0].plot(preds, color = 'r', label = 'Predicted Performance')
    plt.show()
    '''
