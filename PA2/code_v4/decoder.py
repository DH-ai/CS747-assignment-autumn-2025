import argparse
import sys
from collections import deque

# --- Constants and Card Utilities (Reused from Encoder) ---

# The full deck is represented by card indices: 0-12 (Hearts), 13-25 (Diamonds)
FULL_DECK = frozenset(range(26))

def get_card_value(card_idx: int) -> int:
    """Calculates the face value of a card from its index."""
    return (card_idx % 13) + 1

def get_hand_value(hand: frozenset) -> int:
    """Calculates the sum of card values in a hand."""
    if not hand:
        return 0
    return sum(get_card_value(card_idx) for card_idx in hand)

def card_str_to_idx(card_str: str) -> int:
    """Converts a card string like '1H' or '13D' to its integer index."""
    card_str = card_str.strip().upper()
    suit = card_str[-1]
    rank_str = card_str[:-1]
    
    if suit not in ('H', 'D') or not rank_str.isdigit():
        raise ValueError(f"Invalid card format: {card_str}")
        
    rank = int(rank_str)
    if not (1 <= rank <= 13):
        raise ValueError(f"Invalid card rank: {rank}")
        
    base = 0 if suit == 'H' else 13
    return base + rank - 1

def idx_to_card_str(idx: int) -> str:
    """Converts a card index back to its string representation (e.g., 0 -> '1H')."""
    if not (0 <= idx <= 25):
        raise ValueError(f"Invalid card index: {idx}")
        
    suit = 'H' if idx < 13 else 'D'
    rank = (idx % 13) + 1
    return f"{rank}{suit}"

def enumerate_states(threshold: int) -> dict[frozenset, int]:
    """
    Enumerates all possible non-busting hands using BFS.
    This function MUST be identical to the one in the encoder to ensure matching
    state IDs for each hand. A hand is represented as a frozenset of card indices.
    
    Args:
        threshold: The maximum sum of a valid hand.
    
    Returns:
        A dictionary mapping each unique hand (frozenset) to a state ID.
    """
    hand_to_id = {}
    id_counter = 0
    
    initial_hand = frozenset()
    queue = deque([initial_hand])
    visited = {initial_hand}
    
    while queue:
        current_hand = queue.popleft()
        hand_to_id[current_hand] = id_counter
        id_counter += 1
        
        remaining_deck = FULL_DECK - current_hand
        if not remaining_deck:
            continue
            
        for card_to_add in remaining_deck:
            next_hand = current_hand.union({card_to_add})
            if next_hand not in visited:
                if get_hand_value(next_hand) <= threshold:
                    visited.add(next_hand)
                    queue.append(next_hand)
                    
    return hand_to_id

# --- File Parsing ---

def load_policy(filepath: str) -> list[int]:
    """Loads the optimal policy from the planner's output file."""
    actions = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # The action is the second element on each line: V*(s) pi*(s)
                parts = line.split()
                actions.append(int(parts[1]))
        return actions
    except (IOError, IndexError, ValueError, FileNotFoundError) as e:
        print(f"Error: Could not read or parse policy file '{filepath}'.\n{e}", file=sys.stderr)
        sys.exit(1)

def parse_config(filepath: str) -> tuple[int, int, list[int]]:
    """Parses a standard game configuration file."""
    try:
        with open(filepath, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
            
            try:
                config_start_index = lines.index('Configuration:')
            except ValueError:
                raise ValueError("'Configuration:' header not found.")

            if len(lines) < config_start_index + 4:
                raise ValueError("Config file is incomplete.")

            threshold = int(lines[config_start_index + 1])
            bonus = int(lines[config_start_index + 2])
            sequence = [int(x) for x in lines[config_start_index + 3].split()]
            
            return threshold, bonus, sequence
    except (IOError, IndexError, ValueError, FileNotFoundError) as e:
        print(f"Error: Could not read or parse config file '{filepath}'.\n{e}", file=sys.stderr)
        sys.exit(1)

def parse_testcase(filepath: str) -> tuple[int, list[frozenset]]:
    """Parses a testcase file, extracting its threshold and list of hands."""
    hands = []
    threshold = -1
    try:
        with open(filepath, 'r') as f:
            lines = [line.strip() for line in f]
            
            try:
                config_start_index = lines.index('Configuration:')
                threshold = int(lines[config_start_index + 1])
            except (ValueError, IndexError):
                raise ValueError("Testcase file is missing or has a malformed 'Configuration' block.")

            try:
                testcase_start_index = lines.index('Testcase:')
            except ValueError:
                raise ValueError("Testcase file is missing 'Testcase:' header.")
            
            for line in lines[testcase_start_index + 1:]:
                if not line:
                    continue
                card_strs = line.split()
                hand = frozenset(card_str_to_idx(cs) for cs in card_strs)
                hands.append(hand)

        if threshold == -1:
            raise ValueError("Could not determine threshold from testcase file.")
            
        return threshold, hands
    except (IOError, ValueError, FileNotFoundError) as e:
        print(f"Error: Could not read or parse testcase file '{filepath}'.\n{e}", file=sys.stderr)
        sys.exit(1)

# --- Decoder Modes ---

def run_basic_mode(policy: list[int], testcase_path: str):
    """Processes a testcase file and prints the optimal action for each hand."""
    threshold, hands_to_test = parse_testcase(testcase_path)
    hand_to_id = enumerate_states(threshold)
    
    for hand in hands_to_test:
        if hand in hand_to_id:
            state_id = hand_to_id[hand]
            # Policy file only contains entries for non-terminal states 0..N-1
            if state_id < len(policy):
                action = policy[state_id]
                print(action)
            else:
                # Default to 'stop' if state ID is out of policy bounds
                print(27) 
        else:
            # This handles cases where a hand in the test file is not a valid
            # state (e.g., its sum exceeds the threshold). Defaulting to 'stop'
            # is a safe fallback action.
            print(27)

def run_automate_mode(policy: list[int], config_path: str):
    """Iterates through all valid states and prints the optimal action for each."""
    threshold, _, _ = parse_config(config_path)
    hand_to_id = enumerate_states(threshold)
    
    # Sort the hands for a consistent, lexicographically ordered output
    sorted_hands = sorted(hand_to_id.keys(), key=lambda h: sorted(list(h)))
    
    for hand in sorted_hands:
        state_id = hand_to_id[hand]
        
        # Format the card strings for output: sorted by suit, then rank
        sorted_card_indices = sorted(list(hand))
        card_strs = [idx_to_card_str(idx) for idx in sorted_card_indices]
        hand_str = " ".join(card_strs)
        
        # Handle the empty hand for clear output
        if not hand_str:
            hand_str = "<empty>"
        
        if state_id < len(policy):
            action = policy[state_id]
            print(f"{hand_str} -> {action}")
        # We don't print anything for terminal states in this mode

# --- Main Execution ---

def main():
    """Parses arguments and runs the decoder in the correct mode."""
    parser = argparse.ArgumentParser(description="A script to decode the optimal policy for a modified Blackjack game.")
    parser.add_argument("--value_policy", type=str, required=True, help="Path to the value and policy file from the planner.")
    parser.add_argument("--game_config", type=str, help="Path to the game configuration file (for automate mode).")
    parser.add_argument("--testcase", type=str, help="Path to the testcase file with hands to evaluate (for basic mode).")
    
    args = parser.parse_args()
    
    if args.testcase and args.game_config:
        print("Error: Please provide either --testcase (basic mode) or --game_config (automate mode), not both.", file=sys.stderr)
        sys.exit(1)
        
    if not args.testcase and not args.game_config:
        print("Error: You must specify either --testcase or --game_config.", file=sys.stderr)
        sys.exit(1)
    
    policy = load_policy(args.value_policy)
    
    if args.testcase:
        run_basic_mode(policy, args.testcase)
    elif args.game_config:
        run_automate_mode(policy, args.game_config)

if __name__ == "__main__":
    main()
