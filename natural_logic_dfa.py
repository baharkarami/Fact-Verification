# natural_logic_dfa.py

from typing import List, Dict, Optional, Set
import logging

logger = logging.getLogger(__name__)


class NaturalLogicDFA:
    """
    Deterministic Finite Automaton (DFA) for veracity prediction based on Natural Logic.

    This DFA implements the state transition logic described in the ProoFVer paper.
    It uses the letter-set NatOps as input: '=', 'F', 'R', 'N', 'A', 'C', 'I', 'U'.
    States are: S (SUPPORTS), R (REFUTES), N (NOT_ENOUGH_INFO).
    """

    def __init__(self) -> None:
        """
        Initialize the Natural Logic DFA with state transition table.
        """
        self.initial_state: str = 'S'  # Initial state: Claim is tentatively Supported
        self.states: Set[str] = {'S', 'R', 'N'}
        # Valid input NatOps (Letter set from Table 1 and paper description)
        # = (Equivalence), F (Forward Entailment), R (Reverse Entailment),
        # N (Negation/Contradiction), A (Alternation), C (Cover),
        # I (Independence), U (Unassigned/Unknown)
        self.valid_operators: Set[str] = {'=', 'F', 'R', 'N', 'A', 'C', 'I', 'U'}

        # Transition table based on the logic from the ProoFVer paper (Fig 1, Table 1)
        # and the provided `stateChecker` function logic.
        # Key: (Current_State, Input_Operator) -> Next_State
        self.transitions: Dict[tuple[str, str], str] = {
            # --- From State S (SUPPORTS) ---
            ('S', '='): 'S',  # Equivalence preserves support
            ('S', 'F'): 'S',  # Forward Entailment preserves support
            ('S', 'R'): 'N',  # Reverse Entailment preserves support
            ('S', 'N'): 'R',  # Negation/Contradiction refutes the claim
            ('S', 'A'): 'R',  # Alternation (introducing contradiction) refutes
            ('S', 'C'): 'N',  # Cover (adding info) leads to NEI
            ('S', 'I'): 'N',  # Independence leads to NEI
            ('S', 'U'): 'N',  # Unassigned/Unknown leads to NEI

            # --- From State R (REFUTES) ---
            # Most transitions from R lead back to R as refutation is strong.
            # This aligns with the typical interpretation of 'R' as an absorbing state
            # for valid contradicting evidence, as per the paper's DFA design.
            ('R', '='): 'R',  # Equivalence of refuted things stays refuted
            ('R', 'F'): 'N',  # More specific refuted claim stays refuted
            ('R', 'R'): 'R',  # More general refuted claim stays refuted
            ('R', 'N'): 'S',  # Another contradiction reinforces refutation
            ('R', 'A'): 'N',  # Alternation with refuted claim stays refuted
            ('R', 'C'): 'S',  # Covering a refuted claim usually means it's still refuted
            ('R', 'I'): 'N',  # Independence from a refuted claim often means it stays refuted
            ('R', 'U'): 'N',  # Unknown info doesn't change refutation

            # --- From State N (NOT ENOUGH INFO) ---
            # Transitions from N can lead to S or R if decisive evidence is found.
            ('N', '='): 'N',  # Equivalence alone rarely resolves NEI
            ('N', 'F'): 'N',  # Finding a more general true statement can support the specific claim
            ('N', 'R'): 'N',  # Specific evidence for a general claim doesn't resolve NEI about claim
            ('N', 'N'): 'N',  # A direct contradiction found resolves NEI to Refute
            ('N', 'A'): 'N',  # Introducing an alternative that contradicts can refute
            ('N', 'C'): 'N',  # Covering with more info might still leave it unresolved
            ('N', 'I'): 'N',  # Independent info doesn't resolve NEI
            ('N', 'U'): 'N',  # Unknown info doesn't resolve NEI
        }

        # For operators not explicitly defined in transitions, default to N
        # This handles potential 'U' inputs or any unforeseen operator gracefully.
        self.default_next_state: str = 'N'

    def predict(self, natop_sequence: List[str]) -> str:
        """
        Predict veracity based on a sequence of Natural Logic operations.

        Args:
            natop_sequence: List of NatOp symbols (e.g., ['=', 'F', 'N', 'A'])

        Returns:
            Final state as string: 'S' (SUPPORTS), 'R' (REFUTES), or 'N' (NOT_ENOUGH_INFO)

        Raises:
            ValueError: If natop_sequence is empty or contains invalid NatOps
        """
        if not natop_sequence:
            raise ValueError("NatOp sequence cannot be empty")

        current_state = self.initial_state  # Start in state S

        for i, natop in enumerate(natop_sequence):
            # 1. Validate NatOp
            if natop not in self.valid_operators:
                raise ValueError(f"Invalid NatOp '{natop}' at position {i}. Valid NatOps are: {self.valid_operators}")

            # 2. Get next state from transition table
            transition_key = (current_state, natop)
            next_state = self.transitions.get(transition_key)

            # 3. If transition is not defined, use default
            if next_state is None:
                logger.warning(
                    f"Undefined transition: state='{current_state}', operator='{natop}'. Defaulting to '{self.default_next_state}'.")
                next_state = self.default_next_state

            # 4. Update current state
            current_state = next_state

            # 5. Optional: Early termination if reaching a definitive final state like R or N
            #    However, the standard DFA processes all inputs. Early stop is an optimization.
            #    Given 'R' and 'N' are final states, we can stop.
            #    But let's process all to stay true to DFA unless specified otherwise.
            # if current_state in {'R', 'N'}: # R and N are considered final outcomes in ProoFVer context
            #     logger.debug(f"Terminating early at state '{current_state}' after processing {i+1} operators.")
            #     break

        logger.debug(f"DFA prediction complete. Sequence: {natop_sequence} -> Final State: {current_state}")
        return current_state

    # --- Optional utility methods (kept for completeness/debugging) ---

    def get_transition_summary(self, natop_sequence: List[str]) -> List[Dict[str, str]]:
        """Get detailed transition information for debugging."""
        if not natop_sequence:
            return []

        transitions: List[Dict[str, str]] = []
        current_state = self.initial_state

        for natop in natop_sequence:
            if natop not in self.valid_operators:
                transitions.append({
                    'current_state': current_state,
                    'input': natop,
                    'next_state': 'ERROR'
                })
                break

            transition_key = (current_state, natop)
            next_state = self.transitions.get(transition_key, self.default_next_state)

            transitions.append({
                'current_state': current_state,
                'input': natop,
                'next_state': next_state
            })

            current_state = next_state

        return transitions

    def reset(self) -> str:
        """Reset the DFA to its initial state."""
        return self.initial_state

    def is_final_state(self, state: str) -> bool:
        """Check if a state is a final outcome state (R or N). S is initial."""
        # In the context of ProoFVer, S, R, N are all terminal outcomes of the DFA run.
        # But R and N represent definitive verdicts, while S is the initial assumption.
        # Often, reaching R or N signifies the end of meaningful processing.
        return state in {'R', 'N'}

    def get_state_description(self, state: str) -> str:
        """Get human-readable description of a state."""
        descriptions: Dict[str, str] = {
            'S': 'Claim is supported by evidence (Initial State)',
            'R': 'Claim is refuted by evidence',
            'N': 'Insufficient information to determine veracity'
        }
        return descriptions.get(state, 'Unknown state')


# --- Example Usage ---
if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.DEBUG)  # Enable debug logs for this example

    dfa = NaturalLogicDFA()


    example_seq1 = ['F', '=', 'A']  # Forward, Equiv, Alternation
    result1 = dfa.predict(example_seq1)
    print(f"Sequence {example_seq1} leads to state: {result1}")

    # Example 2: Equivalence chain
    example_seq2 = ['=', '=', '=']
    result2 = dfa.predict(example_seq2)
    print(f"Sequence {example_seq2} leads to state: {result2}")

    example_seq3 = ['N']
    result3 = dfa.predict(example_seq3)
    print(f"Sequence {example_seq3} leads to state: {result3}")

    example_seq4 = ['I', 'N']
    result4 = dfa.predict(example_seq4)
    print(f"Sequence {example_seq4} leads to state: {result4}")

    example_seq5 = ['C', 'I']
    result5 = dfa.predict(example_seq5)
    print(f"Sequence {example_seq5} leads to state: {result5}")


    example_seq6 = ['=', 'A', '=']
    result6 = dfa.predict(example_seq6)
    print(f"Paper Fig 2 sequence [=, A, =] leads to state: {result6}")

    try:
        dfa.predict([])
    except ValueError as e:
        print(f"Empty sequence error: {e}")

    # Invalid operator (should raise error)
    try:
        dfa.predict(['=', 'X', 'F'])  # 'X' is invalid
    except ValueError as e:
        print(f"Invalid operator error: {e}")