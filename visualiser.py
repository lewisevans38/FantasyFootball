import pandas as pd
import numpy as np

from dash import Dash, html, dcc, callback, Output, Input
import plotly.express as px



import json


with open("Historic Scores 25.json", "r") as f:

    dict_player_scores = json.load(f)


player_names = dict_player_scores.keys()



app = Dash()

app.layout = [
    html.H1("Player Performance Tracker"),
    dcc.Dropdown(list(player_names), "Erling_Haaland", id ="dropdown-player-names"),
    dcc.Graph(id = "Player-Plots")
    
]

@callback(
    Output("Player-Plots", "figure"),
    Input("dropdown-player-names","value")
    )


def update_line_chart(player_name, dict_player_scores = dict_player_scores):

    # Receive a player name as the input

    df = pd.DataFrame(dict_player_scores[player_name])
    #df.columns[0] = "GameWeeks"

    return px.line(df)#, x = df['GameWeeks'], y = df[['Predicted Scores','Actual Scores']])#.update_layout(xaxis_title="Gameweek", yaxis_title="Game Week Sores")





# Bar Charts showing Average Performance across train/test set. 


def main():
    pass






    
if __name__ == "__main__":

    
    with open("Historic Scores 25.json", "r") as f:

        dict_player_scores = json.load(f)

    app.run(debug=True)





