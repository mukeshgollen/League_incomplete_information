import time
import networkx as nx
from .base_game import BaseGame
import numpy as np
from itertools import product
from tqdm import tqdm


class TADGamePrimitives(BaseGame):
    """
    Unified game class.
    Supported primitives: 1v1, 1v2, 2v1, 2v2

    """

    def __init__(self, graph, goal_positions,
                 num_attackers=2, num_defenders=2,
                 capture_radius=2, tag_radius=1, k=0.5):
        if (num_attackers, num_defenders) not in {(1, 1), (1, 2), (2, 1), (2, 2)}:
            raise ValueError("Supported primitives are 1v1, 1v2, 2v1, and 2v2.")

        # ---- config ----
        self.graph = graph
        self.nodes = list(graph.nodes())
        self.num_nodes = len(self.nodes)
        self.goal_positions = sorted(map(int, goal_positions))
        self.num_attackers = int(num_attackers)
        self.num_defenders = int(num_defenders)
        self.capture_radius = int(capture_radius)
        self.tag_radius = int(tag_radius)
        self.k = k

        # INACTIVE placeholder (index = num_nodes)
        self.INACTIVE = self.num_nodes

        # ---- actions (neighbors + stay); INACTIVE has only stay ----
        self.actions_set = {}
        for i in range(self.num_nodes):
            nbrs = sorted(self.graph.neighbors(i))
            if i in nbrs:  # defensive
                nbrs.remove(i)
            self.actions_set[i] = nbrs + [i]
        # INACTIVE can only stay at INACTIVE
        self.actions_set[self.INACTIVE] = [self.INACTIVE]

        # ---- distances on physical graph (no INACTIVE in metric) ----
        self._dist = np.full((self.num_nodes, self.num_nodes), np.inf, dtype=float)
        for i in range(self.num_nodes):
            self._dist[i, i] = 0.0
        for src, dmap in nx.all_pairs_shortest_path_length(self.graph):
            for dst, d in dmap.items():
                self._dist[src, dst] = float(d)

        # min distance to any goal; INACTIVE gets +inf
        if len(self.goal_positions) == 0:
            base_min_goal = np.full(self.num_nodes, np.inf, dtype=float)
        else:
            cols = np.array(self.goal_positions, dtype=int)
            base_min_goal = np.min(self._dist[:, cols], axis=1)
        # Add INACTIVE distance (always +inf)
        self.min_dist_to_goal = np.concatenate([base_min_goal, [np.inf]])

        # ---- state space size (base + absorbing terminal) ----
        base_states = self._calc_base_state_space()
        self.TERMINAL_STATE = base_states
        self._n_states = base_states + 1  # +1 absorbing state

        # per-state action counts (attackers = player 1, defenders = player 2)
        self._n_actions_1, self._n_actions_2 = self._calc_action_spaces()
        self.max_attacker_actions = max(self._n_actions_1)
        self.max_defender_actions = max(self._n_actions_2)

        # init BaseGame and allocate tensors
        super().__init__(self._n_states, self._n_actions_1, self._n_actions_2)
        self._transitions_to_state = np.zeros(
            (self._n_states, self.max_attacker_actions, self.max_defender_actions),
            dtype=np.int64)
        self._transitions_prob = np.zeros_like(self._transitions_to_state, dtype=float)
        self._transitions_reward = np.zeros_like(self._transitions_to_state, dtype=float)

        print(f"Initialized primitive {self.num_attackers}v{self.num_defenders} "
              f"with {self._n_states} states (including absorbing).")

    # =========================
    #   State encoding utils
    # =========================
    @staticmethod
    def _tri(n: int) -> int:
        """Triangular number counting unordered pairs (i<=j) from 0..n-1."""
        return n * (n + 1) // 2

    @staticmethod
    def _encode_pair(i: int, j: int) -> int:
        if j < i:
            i, j = j, i
        return (j * (j + 1)) // 2 + (j - i)

    @staticmethod
    def _decode_pair(c: int) -> tuple:
        n = int((np.sqrt(1 + 8 * c) - 1) // 2)
        r = c - (n * (n + 1)) // 2
        i1 = n - r
        i2 = n
        return i1, i2

    def _calc_base_state_space(self) -> int:
        if self.num_defenders == 1:
            n_def = self.num_nodes
        else:
            # 2 defenders → include INACTIVE in the triangular encoding only when we have 2 attackers
            n_def = self._tri(self.num_nodes if self.num_attackers == 1 else self.num_nodes + 1)

        if self.num_attackers == 1:
            n_att = self.num_nodes
        else:
            # 2 attackers → include INACTIVE in the triangular encoding
            n_att = self._tri(self.num_nodes + 1)

        return n_def * n_att

    def state_to_positions(self, s: int) -> tuple:
        """Decode global state index to (defenders..., attackers...)"""
        if s == self.TERMINAL_STATE:
            # Return harmless zeros of right arity (not used for transitions anyway).
            if (self.num_attackers, self.num_defenders) == (1, 1):
                return (0, 0)
            if (self.num_attackers, self.num_defenders) == (1, 2):
                return (0, 0, 0)
            if (self.num_attackers, self.num_defenders) == (2, 1):
                return (0, 0, 0)
            # 2v2
            return (0, 0, 0, 0)

        # split into defender/attacker components with correct radix
        if self.num_attackers == 1:
            nA = self.num_nodes  # linear radix
        else:
            nA = self._tri(self.num_nodes + 1)  # triangular radix with INACTIVE

        a_comp = s % nA
        d_comp = s // nA

        # defenders
        if self.num_defenders == 1:
            defenders = [d_comp]
        else:
            defenders = list(self._decode_pair(d_comp))

        # attackers
        if self.num_attackers == 1:
            attackers = [a_comp]
        else:
            attackers = list(self._decode_pair(a_comp))  # elements in 0..N (N==INACTIVE)

        return tuple(defenders + attackers)

    def positions_to_state(self, *positions: int) -> int:
        """Encode (defenders..., attackers...) → state index (non-absorbing)."""
        # defenders
        if self.num_defenders == 1:
            d_comp = positions[0]
        else:
            d_comp = self._encode_pair(positions[0], positions[1])

        # attackers
        if self.num_attackers == 1:
            a_comp = positions[-1]
        else:
            a_comp = self._encode_pair(positions[-2], positions[-1])  # values can be INACTIVE

        # attacker radix
        if self.num_attackers == 1:
            nA = self.num_nodes
        else:
            nA = self._tri(self.num_nodes + 1)

        return d_comp * nA + a_comp

    # =========================
    #   Action spaces
    # =========================
    def _calc_action_spaces(self):
        nA_list, nD_list = [], []
        for s in range(self._n_states):
            if s == self.TERMINAL_STATE:
                nA_list.append(1)
                nD_list.append(1)
                continue

            pos = self.state_to_positions(s)

            # attackers (player 1)
            if self.num_attackers == 1:
                a = pos[-1]
                nA_list.append(len(self.actions_set[a]))
            else:
                a1, a2 = pos[-2], pos[-1]
                nA_list.append(len(self.actions_set[a1]) * len(self.actions_set[a2]))

            # defenders (player 2)
            if self.num_defenders == 1:
                d = pos[0]
                nD_list.append(len(self.actions_set[d]))
            else:
                d1, d2 = pos[0], pos[1]
                nD_list.append(len(self.actions_set[d1]) * len(self.actions_set[d2]))

        return nA_list, nD_list

    # =========================
    #   Helpers
    # =========================
    def _within_radius(self, i: int, j: int, radius: int) -> bool:
        """Distance check (returns False if either index is INACTIVE)."""
        if i == self.INACTIVE or j == self.INACTIVE:
            return False
        return self._dist[i, j] <= radius

    def _attacker_captures_goal(self, idx: int) -> bool:
        """Goal capture (False for INACTIVE)."""
        if idx == self.INACTIVE:
            return False
        return self.min_dist_to_goal[idx] <= self.capture_radius

    def _valid_super_defender_actions(self, s: int):
        """Return list of valid flat defender action indices."""
        if s == self.TERMINAL_STATE:
            return [0]
        return list(range(self._n_actions_2[s]))

    def _valid_super_attacker_actions(self, s: int):
        """Return list of valid flat attacker action indices."""
        if s == self.TERMINAL_STATE:
            return [0]
        return list(range(self._n_actions_1[s]))

    def _decompose_defender_action(self, s: int, d_idx: int):
        """Convert flat defender action index to individual actions."""
        if self.num_defenders == 1:
            return d_idx
        d1, d2 = self.state_to_positions(s)[:2]
        n1 = len(self.actions_set[d1])
        n2 = len(self.actions_set[d2])
        # flat = i*n2 + j  ->  (i, j)
        return (d_idx // n2, d_idx % n2)

    def _decompose_attacker_action(self, s: int, a_idx: int):
        """Convert flat attacker action index to individual actions."""
        if self.num_attackers == 1:
            return a_idx
        a1, a2 = self.state_to_positions(s)[-2:]
        n1 = len(self.actions_set[a1])
        n2 = len(self.actions_set[a2])
        # flat = i*n2 + j  ->  (i, j)
        return (a_idx // n2, a_idx % n2)

    # =========================
    #   Transitions: fill T,P,R
    # =========================
    def generate_compressed_transitions(self):
        """Populate _transitions_to_state, _transitions_prob, _transitions_reward."""
        # Absorbing terminal: self-loop, reward 0
        sT = self.TERMINAL_STATE
        self._transitions_to_state[sT, :, :] = sT
        self._transitions_prob[sT, :, :] = 1.0
        self._transitions_reward[sT, :, :] = 0.0

        # Physical states
        for s in tqdm(range(self._n_states - 1)):
            pos = self.state_to_positions(s)
            defenders = list(pos[:self.num_defenders])
            attackers = list(pos[self.num_defenders:])

            n_def_actions = self._n_actions_2[s]
            n_att_actions = self._n_actions_1[s]

            for a_idx in range(n_att_actions):
                for d_idx in range(n_def_actions):
                    # Decompose flat action indices
                    a_act = self._decompose_attacker_action(s, a_idx)
                    d_act = self._decompose_defender_action(s, d_idx)

                    ns, r = self._one_step_transition(defenders, attackers, d_act, a_act)
                    self._transitions_to_state[s, a_idx, d_idx] = ns
                    self._transitions_prob[s, a_idx, d_idx] = 1.0
                    self._transitions_reward[s, a_idx, d_idx] = r

        # hand off transitions (BaseGame expects to_state + prob)
        self.set_compressed_transitions(self._transitions_to_state, self._transitions_prob)
        self.set_rewards(self._transitions_reward)
        # optional: store a per-state average immediate reward (not required if solver uses R(s,a1,a2))
        # self._rewards = np.sum(self._transitions_reward, axis=(1, 2))
        return self._transitions_to_state, self._transitions_reward

    def _one_step_transition(self, defenders, attackers, d_act, a_act):
        """Deterministic next state + immediate reward given joint actions.

        d_act: int (for 1 defender) or tuple(int, int) (for 2 defenders)
        a_act: int (for 1 attacker) or tuple(int, int) (for 2 attackers)
        """
        # 1) apply actions
        # defenders
        if self.num_defenders == 1:
            next_def = [self.actions_set[defenders[0]][d_act]]
        else:
            next_def = [self.actions_set[defenders[0]][d_act[0]],
                        self.actions_set[defenders[1]][d_act[1]]]

        # attackers
        if self.num_attackers == 1:
            next_att = [self.actions_set[attackers[0]][a_act]]
        else:
            next_att = [self.actions_set[attackers[0]][a_act[0]],
                        self.actions_set[attackers[1]][a_act[1]]]

        # 2) event checks + rewards
        reward = 0.0

        # --- 1v1: single attacker, single defender ---
        if self.num_attackers == 1 and self.num_defenders == 1:
            a = next_att[0]
            # Tagging is preferred over capturing
            if self._within_radius(a, next_def[0], self.tag_radius):
                return self.TERMINAL_STATE, -self.k
            if self._attacker_captures_goal(a):
                return self.TERMINAL_STATE, +1.0
            return self.positions_to_state(*(next_def + next_att)), reward

        # --- 1v2: single attacker, two defenders ---
        if self.num_attackers == 1 and self.num_defenders == 2:
            a = next_att[0]
            # Tagging is preferred over capturing (any defender can tag)
            if any(self._within_radius(a, d, self.tag_radius) for d in next_def):
                return self.TERMINAL_STATE, -self.k
            if self._attacker_captures_goal(a):
                return self.TERMINAL_STATE, +1.0
            # Sort defenders for canonical encoding
            next_def.sort()
            return self.positions_to_state(*(next_def + next_att)), reward

        # --- 2v1 or 2v2: two attackers ---
        attacker_alive = [True, True]
        defender_alive = [True] * self.num_defenders

        # Process each attacker
        for att_idx in range(2):
            a_i = next_att[att_idx]
            # Skip INACTIVE attackers - they were already eliminated in previous step
            if a_i == self.INACTIVE:
                attacker_alive[att_idx] = False
                continue

            # Check tagging FIRST (tagging is preferred over capturing)
            # Only active (non-INACTIVE) defenders who are still alive can tag
            tagged = False
            for def_idx in range(self.num_defenders):
                # Skip INACTIVE defenders or defenders already eliminated this timestep
                if next_def[def_idx] == self.INACTIVE or not defender_alive[def_idx]:
                    continue

                if self._within_radius(a_i, next_def[def_idx], self.tag_radius):
                    reward -= self.k  # Tagged (trade)
                    attacker_alive[att_idx] = False
                    defender_alive[def_idx] = False  # Defender trades their life
                    tagged = True
                    break  # This attacker is tagged, move to next attacker

            # Check capture only if not tagged
            if not tagged and self._attacker_captures_goal(a_i):
                reward += 1.0  # Successful capture
                attacker_alive[att_idx] = False

        # Determine next state based on who's alive

        # 1) If defenders are exhausted this step -> terminal +1 (attackers win)
        if self.num_defenders == 1 and not defender_alive[0]:
            return self.TERMINAL_STATE, +1.0 - self.k
        if self.num_defenders == 2 and not any(defender_alive):
            return self.TERMINAL_STATE, -2 * self.k

        # 2) If all attackers are out -> terminal with the summed reward
        if not any(attacker_alive):
            return self.TERMINAL_STATE, reward

        # 3) Mark eliminated attackers as INACTIVE (safe in 2v1/2v2; attackers' encoding includes INACTIVE)
        for i in range(2):
            if not attacker_alive[i]:
                next_att[i] = self.INACTIVE

        # 4) Mark eliminated defenders as INACTIVE **only if there are two defenders**
        if self.num_defenders == 2:
            for i in range(2):
                if not defender_alive[i]:
                    next_def[i] = self.INACTIVE

        # 5) Canonicalize and encode
        next_att.sort()
        if self.num_defenders == 2:
            next_def.sort()

        ns = self.positions_to_state(*(next_def + next_att))
        # (Optional) safety guard
        # assert 0 <= ns < self._n_states, f"next_state {ns} out of bounds in state with pos {defenders+attackers}"
        return ns, reward
# =========================

if __name__ == "__main__":
    from solver import NashSolver
    import pickle

    with open('/home/mkumar361/PycharmProjects/Comparison/League/data/graphs/grid_10_10_10.pkl', 'rb') as f:
        G = pickle.load(f)
    goal_positions = [35, 54]
    game = TADGamePrimitives(G, goal_positions, num_attackers=1, num_defenders=2)
    # game = MultiDefenderGame(G, goal_positions, num_defenders=2)
    game.generate_terminal_states_and_rewards()
    game.generate_compressed_transitions()
    Solver = NashSolver(game)
    Solver.solve(eps=10, n_policy_eval=7, n_workers=6, save_path=None, save_checkpoint=False, verbose=True)

    with open('1v2_grid_10_10_10_old_one_2v1.pkl', 'wb') as f:
        pickle.dump([Solver.policy_1, Solver.policy_2, Solver.V], f)