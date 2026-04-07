import numpy as np
from scipy.optimize import linprog

# warnings.filterwarnings('ignore', '.*Ill-conditioned*')
DEBUG = True


def linprog_solve(reward_matrix: np.ndarray,
                  precision: int = 4,
                  rng: np.random.Generator | None = None) -> (float, np.ndarray, np.ndarray):
    """
    :param reward_matrix: M x N matrix. The entry of the jointly selected row and column
                          represents the winnings of the row player and the loss of the
                          column player (row maximizes, column minimizes).
    :param precision: precision of the matrix solver
    :param rng: optional numpy random generator; if None, uses default_rng()
    :return: (value of the game, optimal row policy, optimal column policy)
    """

    if rng is None:
        rng = np.random.default_rng()

    reward_matrix = -np.nan_to_num(np.round(reward_matrix, precision))
    m, n = reward_matrix.shape

    # Early-out if zero matrix: just play uniform
    if np.allclose(reward_matrix, 0):
        return 0.0, np.ones(m) / m, np.ones(n) / n

    # ========== Build LP for column player ==========
    # decision vars: y_1,...,y_n, v
    # minimize -v  (C = [0,...,0,-1])
    C = [0.0] * n + [-1.0]

    # constraints: reward_matrix[i_row, :] @ y >= v  for all rows
    # => -reward_matrix[i_row, :] @ y + v <= 0
    A = []
    B = []
    for i_row in range(m):
        col = reward_matrix[i_row, :]
        constraint_row = [-float(item) for item in col] + [1.0]
        A.append(constraint_row)
        B.append(0.0)

    # equality: sum_j y_j = 1
    A_eq_row = [1.0] * n + [0.0]
    A_eq = [A_eq_row]
    B_eq = [1.0]

    # bounds: 0 <= y_j <= 1, v free
    bounds = [(0.0, 1.0)] * n + [(None, None)]

    res = linprog(C, A_ub=A, b_ub=B, A_eq=A_eq, b_eq=B_eq,
                  bounds=bounds, method='highs')

    # ========== Handle failure: random fallback ==========
    if res is None or not res.success:
        print("WARNING: LP failed. Returning random policies. Status:", res)
        policy_row = rng.dirichlet(np.ones(m))
        policy_col = rng.dirichlet(np.ones(n))
        game_value = 0.0
        return game_value, policy_row, policy_col

    # ========== Column policy from primal ==========
    policy_col = np.array(res.x[:-1], dtype=float)
    policy_col[policy_col < 0] = 0.0
    sum_col = policy_col.sum()

    if sum_col <= 0 or not np.isfinite(sum_col):
        # fallback: random policy
        policy_col = rng.dirichlet(np.ones(n))
    else:
        policy_col /= sum_col

    # ========== Row policy from dual ==========
    # res.ineqlin.marginals are duals for A_ub * x <= b_ub
    if not hasattr(res, "ineqlin") or res.ineqlin is None:
        # fallback if duals not available
        policy_row = rng.dirichlet(np.ones(m))
    else:
        policy_row = -np.array(res.ineqlin.marginals, dtype=float)
        policy_row[policy_row < 0] = 0.0
        sum_row = policy_row.sum()

        if sum_row <= 0 or not np.isfinite(sum_row):
            # fallback: random policy
            policy_row = rng.dirichlet(np.ones(m))
        else:
            policy_row /= sum_row

    # NOTE: depending on your sign convention, you might want -res.fun here.
    game_value = res.fun

    return game_value, policy_row, policy_col


def linprog_solve_value(reward_matrix:np.ndarray, precision:int=4) -> float:
    """
    Wrapper of the linprog_solve to only return the value of the game
    :param reward_matrix: M X N Matrix, row maximizes and column minimizes
    :param precision: precision of the matrix solver
    :return: value of the matrix game
    """
    value, _, _ = linprog_solve(reward_matrix=reward_matrix, precision=precision)
    return value

def linprog_solve_child(reward_matrix:np.ndarray, precision:int=4)->(float, np.ndarray, np.ndarray):
    '''
    :param reward_matrix: M X N Matrix. The entry of the jointly selected row and column represents the winnings of the
                         row player and the loss of the column player
                         i.e. row maximizes and column minimizes
    :param precision: precision of the matrix solver
    :return: the value of the game, the optimal policy for the row player and the optimal policy for the column player
    '''

    reward_matrix = -np.nan_to_num(np.round(reward_matrix, precision))
    m, n = reward_matrix.shape[0], reward_matrix.shape[1]

    # save computation if the value matrix is zeros, meaning that the reward hasn't propagated to the state yet
    if np.allclose(reward_matrix, 0):
        return 0

    # Linear program for solving column player's problem
    # Decision variables y1, y2, ..., yn, v
    # Objective is to minimize v, thus objective vector c is 0*y1+0*y2+...+0*yn+v
    C = []
    for i in range(n):
        C.append(0)
    C.append(-1)

    #   Optimality constraints: value_matrix[i_row, :] @ Y >= v for all i_row
    A = []
    for i_row in range(m):
        col = reward_matrix[i_row, :]
        constraint_row = []
        for item in col:
            constraint_row.append(-item)
        constraint_row.append(1)
        A.append(constraint_row)
    B = []
    for i in range(m):
        B.append(0)

    # Probability constraint: y1 + y2 + ... + yn = 1
    A_eq = []
    A_eq_row = []
    for i in range(n):
        A_eq_row.append(1)
    A_eq_row.append(0)
    A_eq.append(A_eq_row)
    B_eq = [1]

    bounds = []
    for i in range(n):
        bounds.append((0, 1))
    bounds.append((None, None))

    # Linprog solves the problem:
    # Minimize c ^ T * x
    # Subject to:
    #   A_ub * x <= b_ub
    #   A_eq * x == b_eq
    #   l <= x <= u
    res = linprog(C, A_ub=A, b_ub=B, A_eq=A_eq, b_eq=B_eq, bounds=bounds, method='highs')
    if res is None or not res.success:
        print("WARNING: LP failed. Status:", res)
        return 0
    return res['fun']