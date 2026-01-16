import pandas as pd
import numpy as np
import os
import json
from preprocess import create_feature_target_set
from sklearn.ensemble import RandomForestRegressor
import gc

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




def train_loop(model, filepath, fixture_filepath, k_folds):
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

def save_historic_performance(model, df_fixtures, filepath, test_set, experiment_name):

    dict_players = {}
    for player_filepath in test_set:

        df = pd.read_csv(filepath.format(player_filepath))
        if len(df) <10:
            continue


        feature_set, target_set = create_feature_target_set(df, df_fixtures)
        
        preds = np.array(model.predict(feature_set))[:,0]
        actuals = np.array(target_set)[:,0]
        players_scores = {'Predicted Scores': list(preds), 'Actual Scores': list(actuals) }

        dict_players[player_filepath] = players_scores

    # Saving Historic Performance
    folder_filepath = "experiments/{}".format(experiment_name)
    try:
        os.mkdir(folder_filepath)

    except FileExistsError:
        print("File Already Exists, Overwriting Results")


    with open(folder_filepath+"/Historic Scores.json", "w") as fp:

        json.dump(dict_players, fp, indent= 4)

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


if __name__ == '__main__':
    


    for n_estimators in [200]:
        print(n_estimators)
        experiment_name = "16th January, Random Forest {} estimators".format(n_estimators)
        print("Initialising Model")
        model = RandomForestRegressor(n_estimators = n_estimators)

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
        
        
        ## 2025 data
        print("Loading in 2025 Data")
        filepath = "data/2025 players"
        fixture_filepath = "data/fixtures/fixtures_25.csv"
        df_fixtures = pd.read_csv(fixture_filepath)
        loop_filepath = filepath + "/{}/gw.csv"

        with open('fold_names_25.json', 'r') as file:

            k_folds_25 = json.load(file)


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
        
        '''
        # Test 2024

        test_errors_24 = test_loop(model_24, test_set)
        print("The model trained on just 2024's performance is {}".format(np.mean(test_errors_24)))


        # Test 2025
        test_errors_25 = test_loop(model_25, test_set)
        print("The model trained on 2024 and 2025's performance is {}".format(np.mean(test_errors_25)))

        

        df = pd.DataFrame([np.mean(test_errors_24)], columns = ['2024'], index = ['Results'])
        df['2025'] = [np.mean(test_errors_25)]

        df.to_csv(experiment_name + ".csv")
        '''

    
    
    
    '''

    dict_performance = {}
    # Validation Pipeline
    dict_model = {}
    for fold_num in k_folds:
        
        print("We are now running " + fold_num)

        model = RandomForestRegressor(n_estimators = n_esimators)

        train_set, test_set = build_train_test_folds(k_folds, fold_num)

        for idx, player_filepath in enumerate(train_set):

            print(player_filepath)
            df = pd.read_csv(filepath.format(player_filepath))
            
            if len(df) <10:
                continue

            feature_set, target_set = create_feature_target_set(df, df_fixtures)
            model, error = train_model(model, feature_set, target_set)
            training_errors.append(error)   
        
        test_errors = []
        for idx, player_filepath in enumerate(test_set): 
            
            print(player_filepath)
            df = pd.read_csv(filepath.format(player_filepath))
            
            if len(df) <10:
                continue

            feature_set, target_set = create_feature_target_set(df, df_fixtures)
            model, error = train_model(model, feature_set, target_set)
            test_errors.append(error)   

        dict_model[fold_num] = model

        dict_performance[fold_num] = {"Train Set": np.mean(training_errors), "Test Set": np.mean(test_errors)}
        




    print(dict_performance)

    # Adding 2025 data into the mix

    ## 2024 data
    print("Loading in 2025 Data")
    filepath = "data/2025 players/{}/gw.csv"
    fixture_filepath = "data/fixtures/fixtures_25.csv"

    df_fixtures = pd.read_csv(fixture_filepath)


    # Implement a K Folder iterator, with the kfold dictionary, slect

    with open('fold_names.json', 'r') as file:

        k_folds = json.load(file)
    
    # Replace player names with player filepaths

    k_folds = {key: ([match_name_to_filepath(player_name, "data/2025 players") for player_name in k_folds[key]])  for key in k_folds}

    train_set, test_set = build_train_test_folds(k_folds, "Fold 1")


    dict_performance = {}
    # Validation Pipeline
    training_errors = []
    for fold_num in k_folds:
        
        print("We are now running " + fold_num)

        model = dict_model[fold_num]

        train_set, test_set = build_train_test_folds(k_folds, fold_num)

        for idx, player_filepath in enumerate(train_set):

            print(player_filepath)
            try:
                df = pd.read_csv(filepath.format(player_filepath))
                
                if len(df) <10:
                    continue

                feature_set, target_set = create_feature_target_set(df, df_fixtures)
                model, error = train_model(model, feature_set, target_set)
                training_errors.append(error)
            except:
                continue
        
        test_errors = []
        for idx, player_filepath in enumerate(test_set): 
            
            print(player_filepath)
            try:
                df = pd.read_csv(filepath.format(player_filepath))
                
                if len(df) <10:
                    continue

                feature_set, target_set = create_feature_target_set(df, df_fixtures)
                model, error = train_model(model, feature_set, target_set)
                test_errors.append(error)  
            except:
                continue 

        dict_model[fold_num] = model

        dict_performance[fold_num] = {"Train Set": np.mean(training_errors), "Test Set": np.mean(test_errors)}

    print(dict_performance)




    # I want to get the 2025 training data to work properly and then measure this against a test set to see if it improves the performance of the model.





    #save_model(model, experiment_name)

    #evaluate_model(model, df_fixtures, test_set, filepath= filepath, experiment_name = experiment_name, model_save=True )
    #save_historic_performance(model, df_fixtures, filepath, test_set, experiment_name)
    '''