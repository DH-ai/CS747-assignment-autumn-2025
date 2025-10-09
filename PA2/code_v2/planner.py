import argparse

parser = argparse.ArgumentParser(description="A very complex MDP planner class.")
parser.add_argument("--mdp", type=str, help="The MDP file to load (required)", required=True)
parser.add_argument("--algorithm", type=str, help="The algorithm to use, options = [hpi, LP]", required=False, default="hpi")
parser.add_argument("--policy", type=str, help="The policy file to save ", required=False)
args = parser.parse_args()
