import pandas as pd
import numpy as np
import os
import json
from preprocess import create_feature_target_set
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from xgboost import XGBRegressor
import re
import pickle



def train_model(model, feature_set, target_set):
    '''
    Takes a model and trains it on another players data.
    '''
    
    model.fit(feature_set, target_set)

    training_prediction_error = np.abs(target_set -  model.predict(feature_set))

    return model, np.sum(training_prediction_error)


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

def build_train_test_folds(k_folds, fold_num):

    train_set = []
    for iter_fold_num in k_folds.keys():

        if iter_fold_num == fold_num:
            continue

        train_set += k_folds[iter_fold_num]


    return train_set, k_folds[fold_num]


def match_name_to_filepath(player, folder_filepath):


    player_firstname = player.split(" ")[0]
    player_surname = player.split(" ")[1]
    
    for player_filepath in os.listdir(folder_filepath):

        if  (player_firstname in player_filepath) &(player_surname in player_filepath):

            return player_filepath




def train_loop(model, filepath, fixture_filepath, k_folds, fold_num = 'Fold 1'):
    '''
    
    Inputs:
    Model
    Filepath
    Fixture Filepath
    K_Folds

    '''
    training_errors = []
    test_errors = []

    print("Loading in Filepaths")
    loop_filepath = filepath + "/{}/gw.csv"
    df_fixtures = pd.read_csv(fixture_filepath)


    k_folds = {key: ([match_name_to_filepath(player_name, filepath) for player_name in k_folds[key]])  for key in k_folds}

    train_set, test_set = build_train_test_folds(k_folds, "Fold 1")

    for player_filepath in (train_set):

        #print(player_filepath)
        df = pd.read_csv(loop_filepath.format(player_filepath))
        
        if len(df) <10:
            continue
        
        feature_set, target_set = create_feature_target_set(df, df_fixtures)
        model, error = train_model(model, feature_set, target_set)
        training_errors.append(error)   

    for player_filepath in (test_set): 
        
        #print(player_filepath)
        df = pd.read_csv(loop_filepath.format(player_filepath))
        
        if len(df) <10:
            continue

        feature_set, target_set = create_feature_target_set(df, df_fixtures)
        _, error = train_model(model, feature_set, target_set)
        test_errors.append(error)   



    dict_performance = {"Train Set": np.mean(training_errors), "Test Set": np.mean(test_errors)}

    return model, dict_performance



def evaluate_model(model, df_fixture, test_set, experiment_name, filepath, model_save = False):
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

        feature_set, target_set = create_feature_target_set(df,df_fixtures)
        prediction_error = np.mean(np.abs(target_set - model.predict(feature_set)))
        test_errors.append(prediction_error)


    if model_save:

        df_results = pd.DataFrame(test_errors, columns = ['Averaged Loss'], index = test_set)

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

def calc_historic_performance(model, df_fixtures, filepath, test_set):

    dict_players = {}
    for player_filepath in test_set:

        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            continue


        feature_set, target_set = create_feature_target_set(df, df_fixtures)
        
        preds = np.array(model.predict(feature_set))[:,0]
        actuals = np.array(target_set)[:,0]
        players_scores = {'Predicted Scores': list(preds.astype("float64")), 'Actual Scores': list(actuals) }

        player_name = re.split("_\d+", player_filepath)[0]
        dict_players[player_name] = players_scores

    return dict_players


def save_model(model, experiment_name):


    folder_filepath = "experiments/{}".format(experiment_name)
    
    # Create os list

    try:
        os.mkdir(folder_filepath)

    except FileExistsError:
        print("File Already Exists, Overwriting Results")

    # Saving Model

    pickle.dump(model, open(folder_filepath + "/random_forest.pickle", "wb"))



    pickle.dump(model, open(folder_filepath + "/random_forest.pickle", "wb"))

def validation_pipeline(filepath, fixture_filepath, k_folds, n_estimators):

    training_errors = []


    print("Loading in Filepaths")
    loop_filepath = filepath + "/{}/gw.csv"
    df_fixtures = pd.read_csv(fixture_filepath)


    k_folds = {key: ([match_name_to_filepath(player_name, filepath) for player_name in k_folds[key]])  for key in k_folds}

    dict_historic_performance = {}
    for idx, fold_num in enumerate(k_folds.keys()):
        if idx>=1:
            continue
        model = XGBRegressor(n_estimators = n_estimators, max_depth=7, eta=0.1, subsample=0.7, colsample_bytree=1)
        train_set, test_set = build_train_test_folds(k_folds, fold_num)
        training_errors = []

        for player_filepath in (train_set):

            df = pd.read_csv(loop_filepath.format(player_filepath))
            
            if len(df) <10:
                continue
            
            feature_set, target_set = create_feature_target_set(df, df_fixtures)
            model, error = train_model(model, feature_set, target_set)
            training_errors.append(error)   

        print("{}'th fold is done. The training error is {}".format(idx+1, np.mean(training_errors)))


        dict_test_players = calc_historic_performance(model, df_fixtures, loop_filepath, test_set)
        for player in dict_test_players.keys():
            
            dict_historic_performance[player] = dict_test_players[player]


    return dict_historic_performance


def loss_metrics(dict_historic_performance):


    dict_results = {}
    total_mse = 0
    
    for player in dict_historic_performance:

        dict_results[player] = {'MSE': mean_squared_error(dict_historic_performance[player]['Predicted Scores'],dict_historic_performance[player]['Actual Scores']),
                                'MAPE': mean_absolute_percentage_error(dict_historic_performance[player]['Predicted Scores'],dict_historic_performance[player]['Actual Scores'])}
        total_mse += mean_squared_error(dict_historic_performance[player]['Predicted Scores'],dict_historic_performance[player]['Actual Scores'])
        

    dict_results['Total'] = {'MSE':total_mse, 'MAPE':0}
    
    return dict_results





if __name__ == '__main__':
    


    for n_estimators in [100,500,1000,2500]:



        print(n_estimators)
        experiment_name = "18th January, XGBoost {} estimators".format(n_estimators)
        print("Initialising Model")
        
        '''
        model = XGBRegressor(n_estimators = n_estimators, max_depth=7, eta=0.1, subsample=0.7, colsample_bytree=1)

        ## 2024 data
        print("Loading in 2024 Data")
        filepath = "data/2024 players"
        fixture_filepath = "data/fixtures/fixtures_24.csv"
        df_fixtures = pd.read_csv(fixture_filepath)


        with open('fold_names.json', 'r') as file:

            k_folds = json.load(file)

        model_24, dict_performance = train_loop(model, filepath, fixture_filepath, k_folds)

        # Replace player names with player filepaths

        k_folds = {key: ([match_name_to_filepath(player_name, "data/2024 players") for player_name in k_folds[key]])  for key in k_folds}

        train_set, test_set = build_train_test_folds(k_folds, "Fold 1")
        '''
        



        ## 2025 data
        print("Loading in 2025 Data")
        filepath = "data/2025 players"
        fixture_filepath = "data/fixtures/fixtures_25.csv"
        df_fixtures = pd.read_csv(fixture_filepath)

        with open('fold_names_25.json', 'r') as file:

            k_folds = json.load(file)


        dict_historic_performance = validation_pipeline(filepath, fixture_filepath, k_folds, n_estimators)
        dict_results = loss_metrics(dict_historic_performance)

        with open("Historic Scores with KFold {} estimators.json".format(n_estimators), "w") as f:
            json.dump(dict_historic_performance, f, indent=4)
        

        with open("Loss Metrics with KFold {} estimators.json".format(n_estimators), "w") as f:
            json.dump(dict_results, f, indent=4)


        





        '''
        model_25, dict_performance_25 = train_loop(model_24,filepath, fixture_filepath, k_folds_25)
        
        
        ## Test performance of both models on the 2025 test set
        k_folds_25 = {key: ([match_name_to_filepath(player_name, filepath) for player_name in k_folds_25[key]])  for key in k_folds_25}
        train_set, test_set = build_train_test_folds(k_folds_25, "Fold 1")
        
        
        def test_loop(model, test_set):
            test_errors = []
            for player_filepath in (test_set): 
                
                #print(player_filepath)
                df = pd.read_csv(loop_filepath.format(player_filepath))
                
                if len(df) <10:
                    continue

                feature_set, target_set = create_feature_target_set(df, df_fixtures)
                _, error = train_model(model, feature_set, target_set)
                test_errors.append(error)

            return test_errors



        save_model(model_25,experiment_name)
        
        full_set = train_set + test_set

        dict_historic_scores_25 = calc_historic_performance(model_25, df_fixtures, loop_filepath, full_set, experiment_name)


        # Want to now work to save historic scores for each player.

        '''