import argparse
import sys
import numpy as np
from pulp import LpProblem, LpVariable, LpMinimize, lpSum

parser = argparse.ArgumentParser(description="A very complex MDP planner class.")
parser.add_argument("--mdp", type=str, help="The MDP file to load (required)", required=True)
parser.add_argument("--algorithm", type=str, help="The algorithm to use, options = [hpi, LP]", required=False, default="hpi")
parser.add_argument("--policy", type=str, help="The policy file to save, for which the value function V^π is to be evaluated ", required=False)
args = parser.parse_args()

def read_mdp(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    numStates = int(lines[0].split()[1])
    numActions = int(lines[1].split()[1])
    end_states = set(map(int, lines[2].split()[1:]))
    transitions = {}
    mdptype = lines[-2].split()[1]
    gamma = float(lines[-1].split()[1])
    
    for line in lines[3:-2]:
        if line.startswith('transition'):
            parts = line.split()
            s1, a, s2, r, p = int(parts[1]), int(parts[2]), int(parts[3]), float(parts[4]), float(parts[5])
            if (s1, a) not in transitions:
                transitions[(s1, a)] = []
            transitions[(s1, a)].append((s2, r, p))
    
    return numStates, numActions, end_states, transitions, mdptype, gamma

def policy_evaluation(numStates, numActions, transitions, policy, gamma, end_states):
    # Solve V = R + gamma P V for the given policy
    A = np.zeros((numStates, numStates))
    b = np.zeros(numStates)
    
    for s in range(numStates):
        if s in end_states:
            A[s, s] = 1
            b[s] = 0
        else:
            a = policy[s]
            if (s, a) not in transitions:
                A[s, s] = 1
                b[s] = 0
            else:
                A[s, s] = 1
                for s2, r, p in transitions[(s, a)]:
                    A[s, s2] -= gamma * p
                    b[s] += p * r
    
    V = np.linalg.solve(A, b)
    return V

def howards_policy_iteration(numStates, numActions, transitions, gamma, end_states):
    policy = np.zeros(numStates, dtype=int)  # Start with policy 0 for all states
    while True:
        V = policy_evaluation(numStates, numActions, transitions, policy, gamma, end_states)
        improved = False
        for s in range(numStates):
            if s in end_states:
                continue
            max_q = float('-inf')
            best_a = policy[s]
            for a in range(numActions):
                if (s, a) not in transitions:
                    continue
                q = sum(p * (r + gamma * V[s2]) for s2, r, p in transitions[(s, a)])
                if q > max_q:
                    max_q = q
                    best_a = a
            if best_a != policy[s]:
                policy[s] = best_a
                improved = True
        if not improved:
            break
    return V, policy

def linear_programming(numStates, numActions, transitions, gamma, end_states):
    prob = LpProblem("MDP_LP", LpMinimize)
    V = [LpVariable(f"V_{s}", lowBound=None) for s in range(numStates)]
    
    prob += lpSum(V)
    
    for s in range(numStates):
        if s in end_states:
            prob += V[s] == 0
        else:
            for a in range(numActions):
                if (s, a) not in transitions:
                    continue
                rhs = sum(p * (r + gamma * V[s2]) for s2, r, p in transitions[(s, a)])
                prob += V[s] >= rhs
    
    prob.solve()
    V_opt = np.array([v.varValue for v in V])
    
    # Extract policy
    policy = np.zeros(numStates, dtype=int)
    for s in range(numStates):
        if s in end_states:
            policy[s] = 0
        else:
            max_q = float('-inf')
            for a in range(numActions):
                if (s, a) not in transitions:
                    continue
                q = sum(p * (r + gamma * V_opt[s2]) for s2, r, p in transitions[(s, a)])
                if q > max_q:
                    max_q = q
                    policy[s] = a
    
    return V_opt, policy

def evaluate_policy(numStates, numActions, transitions, policy_file, gamma, end_states):
    policy = []
    with open(policy_file, 'r') as f:
        for line in f:
            policy.append(int(line.strip()))
    policy = np.array(policy)
    V = policy_evaluation(numStates, numActions, transitions, policy, gamma, end_states)
    return V, policy

# Main logic
numStates, numActions, end_states, transitions, mdptype, gamma = read_mdp(args.mdp)

if args.policy:
    V, policy = evaluate_policy(numStates, numActions, transitions, args.policy, gamma, end_states)
else:
    if args.algorithm.lower() == 'lp':
        V, policy = linear_programming(numStates, numActions, transitions, gamma, end_states)
    else:  # default or hpi
        V, policy = howards_policy_iteration(numStates, numActions, transitions, gamma, end_states)

for s in range(numStates):
    print(f"{V[s]:.6f} {policy[s]}")
