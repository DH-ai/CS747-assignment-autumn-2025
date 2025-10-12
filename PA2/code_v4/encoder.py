import argparse
import sys
from collections import deque, defaultdict

# --- Constants and Card Utilities ---

# 0-12: Hearts, corresponding to values 1-13
# 13-25: Diamonds, corresponding to values 1-13
FULL_DECK = frozenset(range(26))
MAX_STATES = 10000  # Arbitrary limit 

def get_card_value(card_idx: int) -> int:
    
    # (0 % 13) + 1 = 1, (12 % 13) + 1 = 13, (13 % 13) + 1 = 1
    return (card_idx % 13) + 1

def get_hand_value(hand: frozenset) -> int:
    if not hand:
        return 0
    return sum(get_card_value(card_idx) for card_idx in hand)

def parse_config(filepath: str) -> tuple[int, int, list[int]]:
    try:
        with open(filepath, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            
            # Find the line after "Configuration:"
            try:
                config_start_index = lines.index('Configuration:')
            except ValueError:
                raise ValueError("'Configuration:' header not found in config file.")

            if len(lines) < config_start_index + 4:
                raise ValueError("Config file is incomplete after 'Configuration:' header.")

            # Read the next three lines for game parameters
            threshold = int(lines[config_start_index + 1])
            bonus = int(lines[config_start_index + 2])
            sequence_str = lines[config_start_index + 3].split()
            
            if len(sequence_str) != 3:
                raise ValueError("Bonus sequence must contain exactly 3 numbers.")
            
            sequence = [int(x) for x in sequence_str]
            
            return threshold, bonus, sequence
    except (IOError, IndexError, ValueError, FileNotFoundError) as e:
        print(f"Error reading or parsing config file '{filepath}': {e}", file=sys.stderr)
        sys.exit(1)


def enumerate_states(threshold: int) -> dict[frozenset, int]:

    hand_to_id = {}
    id_counter = 0
    
    # \start the search with the empty hand
    initial_hand = frozenset()
    queue = deque([initial_hand])
    visited = {initial_hand}
    
    while queue:
        if id_counter >= MAX_STATES:
            break
        current_hand = queue.popleft()
        
        # Assign a unique ID to this valid hand
        hand_to_id[current_hand] = id_counter
        id_counter += 1
        
        # Explore next possible hands by adding one card from the remaining deck
        remaining_deck = FULL_DECK - current_hand
        if not remaining_deck:
            continue
            
        for card_to_add in remaining_deck:
            next_hand = current_hand.union({card_to_add})
            if next_hand not in visited:
                # Only add hands that do not exceed the threshold to the queue
                if get_hand_value(next_hand) <= threshold:
                    visited.add(next_hand)
                    queue.append(next_hand)
                    
    return hand_to_id



def generate_mdp(threshold: int, bonus: int, sequence: list[int]):
    """
    Generates and prints the full MDP definition to standard output.
    
    Args:
        threshold: The maximum sum of a valid hand.
        bonus: The bonus reward for the special sequence.
        sequence: A list of 3 card values for the bonus.
    """
    hand_to_id = enumerate_states(threshold)
    num_hand_states = len(hand_to_id)
    
    id_bust = num_hand_states
    id_stop = num_hand_states + 1
    num_states = num_hand_states + 2
    
    id_to_hand = {v: k for k, v in hand_to_id.items()}
    
    print(f"numStates {num_states}")
    print("numActions 28")
    print(f"end {id_bust} {id_stop}")

    for s_id in range(num_hand_states):
        current_hand = id_to_hand[s_id]
        
        # --- Action 0: add ---
        remaining_deck = FULL_DECK - current_hand
        if remaining_deck:
            prob = 1.0 / len(remaining_deck)
            for card_to_add in remaining_deck:
                next_hand = current_hand.union({card_to_add})
                
                # If hand value is too high OR the state wasn't enumerated (due to MAX_STATES), go to Bust.
                if get_hand_value(next_hand) > threshold or next_hand not in hand_to_id:
                    s_prime_id = id_bust
                else:
                    s_prime_id = hand_to_id[next_hand]
                
                print(f"transition {s_id} 0 {s_prime_id} 0.0 {prob:.10f}")

        # --- Actions 1-26: swap ---
        for action_id in range(1, 27):
            card_to_swap_idx = action_id - 1
            
            if card_to_swap_idx in current_hand:
                hand_after_removing = current_hand - {card_to_swap_idx}
                deck_for_drawing = FULL_DECK - hand_after_removing
                
                if deck_for_drawing:
                    prob = 1.0 / len(deck_for_drawing)
                    transitions = defaultdict(float)
                    for card_to_draw in deck_for_drawing:
                        next_hand = hand_after_removing.union({card_to_draw})
                        
                        # If hand value is too high OR the state wasn't enumerated (due to MAX_STATES), go to Bust.
                        if get_hand_value(next_hand) > threshold or next_hand not in hand_to_id:
                           s_prime_id = id_bust
                        else:
                           s_prime_id = hand_to_id[next_hand]
                        
                        transitions[s_prime_id] += prob
                    
                    for s_prime_id, total_prob in transitions.items():
                         print(f"transition {s_id} {action_id} {s_prime_id} 0.0 {total_prob:.10f}")

        # --- Action 27: stop ---
        final_value = float(get_hand_value(current_hand))
        
        hand_values = {get_card_value(c) for c in current_hand}
        if set(sequence).issubset(hand_values):
            final_value += bonus
        
        print(f"transition {s_id} 27 {id_stop} {final_value} 1.0")

    print("mdptype episodic")
    print("discount 1.0")



def main():
    parser = argparse.ArgumentParser(description="A script to encode a modified Blackjack game into an MDP file.")
    parser.add_argument("--game_config", type=str, required=True, help="Path to the game configuration file.")
    parser.add_argument("--max_states", type=int, help="Maximum number of states to enumerate.",default=10000)
    args = parser.parse_args()

    threshold, bonus, sequence = parse_config(args.game_config)
    if args.max_states:
        global MAX_STATES
        MAX_STATES = args.max_states
    generate_mdp(threshold, bonus, sequence)


if __name__ == "__main__":
    main()
