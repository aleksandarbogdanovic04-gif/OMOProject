import random
import pickle
import torch
import torch.nn as nn
import torch.optim as optim

# =========================================================
# ===================== BOARD =============================
# =========================================================


def empty_board():
    return [[" "] * 3 for _ in range(3)]


def get_state(board):
    return "".join(cell for row in board for cell in row)


def available_moves(board):

    moves = []

    for i in range(3):
        for j in range(3):
            if board[i][j] == " ":
                moves.append((i, j))

    return moves


# =========================================================
# ===================== PRINT UI ==========================
# =========================================================


def print_board(board):

    print("\n    1   2   3")

    for i in range(3):
        print(i + 1, end="   ")

        for j in range(3):
            print(board[i][j], end="")

            if j < 2:
                print(" | ", end="")

        print()

        if i < 2:
            print("   ---+---+---")

    print()


# =========================================================
# ===================== WIN CHECK =========================
# =========================================================


def check_winner(board):

    lines = []

    for r in board:
        lines.append(r)

    for c in range(3):
        lines.append([board[0][c], board[1][c], board[2][c]])

    lines.append([board[0][0], board[1][1], board[2][2]])
    lines.append([board[0][2], board[1][1], board[2][0]])

    for l in lines:
        if l == ["X", "X", "X"]:
            return "X"

        if l == ["O", "O", "O"]:
            return "O"

    if all(cell != " " for row in board for cell in row):
        return "draw"

    return None


# =========================================================
# ===================== Q-LEARNING ========================
# =========================================================

ALPHA = 0.2
GAMMA = 0.95
EPSILON = 1.0
EPSILON_MIN = 0.01
EPSILON_DECAY = 0.99999
EPISODES = 300000

Q = {}


def get_q(s, a):
    if s not in Q:
        Q[s] = {}
    if a not in Q[s]:
        Q[s][a] = 0.0
    return Q[s][a]


def choose(s, m, eps):

    if random.random() < eps:
        return random.choice(m)

    return max(m, key=lambda a: get_q(s, a))


def update(s, a, r, s2, m2):

    old = get_q(s, a)
    future = 0 if not m2 else max(get_q(s2, x) for x in m2)

    Q[s][a] = old + ALPHA * (r + GAMMA * future - old)


def train_q():

    global EPSILON

    print("\nTraining Q-learning...\n")

    for ep in range(EPISODES):
        board = empty_board()
        player = "X"

        while True:
            s = get_state(board)
            m = available_moves(board)

            a = choose(s, m, EPSILON)

            board[a[0]][a[1]] = player

            s2 = get_state(board)
            w = check_winner(board)

            if w == player:
                update(s, a, 1, s2, [])
                break

            elif w == "draw":
                update(s, a, 0.2, s2, [])
                break

            else:
                update(s, a, 0, s2, available_moves(board))

            player = "O" if player == "X" else "X"

        EPSILON = max(EPSILON_MIN, EPSILON * EPSILON_DECAY)

    with open("q_table.pkl", "wb") as f:
        pickle.dump(Q, f)

    print("Q-learning готов!")


# =========================================================
# ===================== NEURAL NET ========================
# =========================================================


class Net(nn.Module):
    def __init__(self):

        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(9, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 9)
        )

    def forward(self, x):
        return self.model(x)


def convert(s):

    return [1 if c == "X" else -1 if c == "O" else 0 for c in s]


def train_nn():

    with open("q_table.pkl", "rb") as f:
        q = pickle.load(f)

    X, Y = [], []

    for s, acts in q.items():
        x = convert(s)
        y = [0.0] * 9

        for (i, j), v in acts.items():
            y[i * 3 + j] = v

        X.append(x)
        Y.append(y)

    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)

    model = Net()
    opt = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    for e in range(300):
        pred = model(X)
        loss = loss_fn(pred, Y)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if e % 50 == 0:
            print("epoch", e, loss.item())

    torch.save(model.state_dict(), "nn.pth")
    print("NN готова!")


def load_nn():

    m = Net()
    m.load_state_dict(torch.load("nn.pth"))
    m.eval()
    return m


def sync_training():

    global Q

    print("\n=== СИНХРОННОЕ ОБУЧЕНИЕ ===\n")

    # 1. TRAIN Q-LEARNING
    print("1) Обучение Q-learning...")

    train_q()

    # фиксируем Q
    with open("q_table.pkl", "rb") as f:
        Q = pickle.load(f)

    print("\nQ-learning зафиксирован\n")

    # 2. TRAIN NN
    print("2) Обучение нейросети...")

    train_nn()

    print("\n=== ГОТОВО ===\n")


# =========================================================
# ===================== AI MOVES ==========================
# =========================================================


def q_move(board):

    s = get_state(board)
    m = available_moves(board)

    return max(m, key=lambda a: get_q(s, a))


def nn_move(board, model):

    s = torch.tensor([convert(get_state(board))], dtype=torch.float32)

    with torch.no_grad():
        out = model(s)[0]

    m = available_moves(board)

    return max(m, key=lambda a: out[a[0] * 3 + a[1]].item())


# =========================================================
# ===================== GAMES =============================
# =========================================================


def show_result(winner):

    if winner == "draw":
        print("\n🤝 НИЧЬЯ!")
    elif winner == "X":
        print("\n🏆 Победил X!")
    else:
        print("\n🏆 Победил O!")


# ---------------------
def play_q():

    with open("q_table.pkl", "rb") as f:
        Q.update(pickle.load(f))

    board = empty_board()

    while True:
        print_board(board)

        x = int(input("Внесите строку (1-3): ")) - 1
        y = int(input("Внесите столбец (1-3): ")) - 1

        board[x][y] = "X"

        w = check_winner(board)
        if w:
            print_board(board)
            show_result(w)
            break

        a = q_move(board)
        board[a[0]][a[1]] = "O"

        w = check_winner(board)
        if w:
            print_board(board)
            show_result(w)
            break


# ---------------------
def play_nn():

    model = load_nn()
    board = empty_board()

    while True:
        print_board(board)

        x = int(input("Внесите строку (1-3): ")) - 1
        y = int(input("Внесите столбец (1-3): ")) - 1

        board[x][y] = "X"

        w = check_winner(board)
        if w:
            print_board(board)
            show_result(w)
            break

        a = nn_move(board, model)
        board[a[0]][a[1]] = "O"

        w = check_winner(board)
        if w:
            print_board(board)
            show_result(w)
            break


# ---------------------
def ai_vs_ai():

    model = load_nn()
    board = empty_board()

    turn = "Q"

    print("\nQ = X | NN = O\n")

    while True:
        print_board(board)

        if turn == "Q":
            print("👉 Ходит Q (X)")
            a = q_move(board)
            board[a[0]][a[1]] = "X"
            turn = "NN"

        else:
            print("👉 Ходит NN (O)")
            a = nn_move(board, model)
            board[a[0]][a[1]] = "O"
            turn = "Q"

        w = check_winner(board)

        if w:
            print_board(board)

            if w == "X":
                print("🏆 Победил Q-learning (X)")
            elif w == "O":
                print("🏆 Победила нейросеть (O)")
            else:
                print("🤝 Ничья")

            break


def ai_vs_ai_100():

    model = load_nn()

    q_win = 0
    nn_win = 0
    draw = 0

    print("\nЗапуск 100 игр AI vs AI...\n")

    for _ in range(100):
        board = empty_board()
        turn = "Q"

        while True:
            if turn == "Q":
                a = q_move(board)
                board[a[0]][a[1]] = "X"
                turn = "NN"

            else:
                a = nn_move(board, model)
                board[a[0]][a[1]] = "O"
                turn = "Q"

            w = check_winner(board)

            if w:
                if w == "X":
                    q_win += 1

                elif w == "O":
                    nn_win += 1

                else:
                    draw += 1

                break

    print("\n========== РЕЗУЛЬТАТ ==========")
    print(f"Q-learning побед: {q_win}")
    print(f"Neural Net побед: {nn_win}")
    print(f"Ничьи: {draw}")
    print("================================\n")


# =========================================================
# ===================== MENU ==============================
# =========================================================

if __name__ == "__main__":
    while True:
        print("\n===================")
        print("1 Train Q-learning and NN")
        print("2 Play vs Q")
        print("3 Play vs NN")
        print("4 AI vs AI")
        print("5 100 games AI vs AI")
        print("6 Exit")
        print("===================")

        c = input(">> ")

        if c == "1":
            sync_training()

        elif c == "2":
            play_q()

        elif c == "3":
            play_nn()

        elif c == "4":
            ai_vs_ai()

        elif c == "5":
            ai_vs_ai_100()

        elif c == "6":
            break
