import base64
import cv2
import numpy as np

from collections import deque

from flask import Flask
from flask import jsonify
from flask import render_template
from flask import request

from board_recognition.resnet_18.predict_board import predict_board as predict_board_resnet
from board_recognition.resnet_18.predict_board import to_fen

from board_recognition.vision_transformer.predict_board import predict_board as predict_board_vit

from min_max_alpha_beta_pruning.constants import FILES
from min_max_alpha_beta_pruning.constants import MAX_PIECES
from min_max_alpha_beta_pruning.constants import MIN_CONFIDENCE
from min_max_alpha_beta_pruning.constants import PIECE_NAMES

from min_max_alpha_beta_pruning.piece import Piece
from min_max_alpha_beta_pruning.player import Player
from min_max_alpha_beta_pruning.position import Position
from min_max_alpha_beta_pruning.chess_board import ChessBoard
from min_max_alpha_beta_pruning.chess_rules import ChessRules
from min_max_alpha_beta_pruning.min_max_alpha_beta_pruning import GetMinMaxMove

from policy_network.policy_adapter import GetPolicyMove

HISTORY_FRAMES = 5 

class Server:
    def __init__(self):
        self.app = Flask(__name__)
        self._register_routes()

        self.is_chess_updated = True
        self.chess = ChessBoard()
        self.chess_rules = ChessRules(self.chess)
        self.white_player = Player("AI", "white", self.chess, self.chess_rules, None)
        self.black_player = Player("AI", "black", self.chess, self.chess_rules, None)                           
        self.moves = {"white": None, "black": None}
        self.engine = None                            

        self.frames = deque(maxlen=HISTORY_FRAMES)

    def _register_routes(self):
        self.app.route("/")(self.index)
        self.app.route("/predict", methods=["POST"])(self.predict)

    def index(self):
        return render_template("index.html", files=FILES)

    def predict(self):
        data = request.get_json()
        data_url = data.get("image")
        min_max = data.get("min_max", True)                   
        policy_network = data.get("policy_network", False)
        vit = data.get("vit", False)                          
        resnet = data.get("resnet", True)
        if not data_url:
            return jsonify({"error": "No image data provided."}), 400

        frame = self.decode_image(data_url)
        if frame is None:
            return jsonify({"error": "Could not read the image."}), 400



        self.frames.clear()
        if vit:
            result = predict_board_vit(frame)
        if resnet:
            result = predict_board_resnet(frame)


        if result is None:
            return jsonify({"error": "Board not found. Make sure the whole board is in the picture."}), 400

        rows, confidence = self.predict_new_chess(result)
        self.update_board(rows, confidence)

        if self.is_chess_updated or self.engine != (min_max, policy_network):
            self.moves = self.find_best_moves(min_max, policy_network)
            self.is_chess_updated = False
            self.engine = (min_max, policy_network)

        return jsonify({
            "board": self.board_to_json(),
            "moves": self.moves_to_json(),
            "message": "Live",
        })

    def run(self, host="0.0.0.0", port=5555):
        self.app.run(host=host, port=port, debug=True)

    # ---------------------------------------------------------------------------
    # Computer Vision
    # ---------------------------------------------------------------------------

    def decode_image(self, data_url):
        img_bytes = base64.b64decode(data_url.split(",")[1])
        return cv2.imdecode(np.frombuffer(img_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    def update_board(self, rows, confidence):
        for row, line in enumerate(rows):
            for col, name in enumerate(line):
                position = Position(row, col)
                piece = Piece(name, confidence=confidence[row][col])
                previous_piece = self.chess.get_piece(position)
                if previous_piece is None or previous_piece.name != name:  self.is_chess_updated = True
                self.chess.add_piece(position, piece)
                
    # ---------------------------------------------------------------------------
    # Engine
    # ---------------------------------------------------------------------------

    def find_best_moves(self, min_max, policy_network):
        if self.chess.get_position("K") is None or self.chess.get_position("k") is None:
            return {
                "white": None, 
                "black": None
            }
        try:
            if min_max:
                return {
                    "white": GetMinMaxMove(self.white_player),
                    "black": GetMinMaxMove(self.black_player)
                }
            if policy_network:
                return {
                    "white": GetPolicyMove(self.white_player),
                    "black": GetPolicyMove(self.black_player)
                }
        except Exception as e:
            print(f"Move search failed: {e}")
        return {
            "white": None,
            "black": None
        }

    # ---------------------------------------------------------------------------
    # Json output
    # ---------------------------------------------------------------------------

    def board_to_json(self):
        white_move = self.moves.get("white")  
        black_move = self.moves.get("black")

        if white_move and black_move:
            white_from, white_to = white_move
            black_from, black_to = black_move

            self.chess.get_piece(white_from).highlight = "white-from"
            self.chess.get_piece(white_to).highlight = "white-to"
            self.chess.get_piece(black_from).highlight = "black-from"
            self.chess.get_piece(black_to).highlight = "black-to"

        squares = self.chess.to_json()
        return squares

    def moves_to_json(self):
        white_move = self.moves.get("white")  
        black_move = self.moves.get("black")

        if not white_move or not black_move:
            return {"white": None, "black": None}

        white_from, white_to = white_move
        black_from, black_to = black_move
        white_piece = self.chess.get_piece(white_from)
        black_piece = self.chess.get_piece(black_from)

        return {
            "white": {
                "text": f"{(white_from.square_name())} -> {white_to.square_name()}",
                "symbol": white_piece.symbol,
                "name": white_piece.full_name,
            },
            "black": {
                "text": f"{black_from.square_name()} -> {black_to.square_name()}",
                "symbol": black_piece.symbol,
                "name": black_piece.full_name,
            }
        }

    # ---------------------------------------------------------------------------
    # History: combine the last few scans into one board
    # ---------------------------------------------------------------------------

    def predict_new_chess(self, result):
        rows, confidence, fen, probs = result         
        self.frames.append((rows, confidence, probs))
        rows, confidence = self.combine_votes()
        rows, confidence = self.apply_piece_limits(rows, confidence)
        return rows, confidence

    def combine_votes(self):
        scans = len(self.frames)
        rows, confidence = [], []

        for row in range(8):
            row_letters, row_confidence = "", []
            for col in range(8):
                votes = {}                                    
                for frame_rows, frame_confidence, _ in self.frames:
                    letter = frame_rows[row][col]
                    votes[letter] = votes.get(letter, 0.0) + frame_confidence[row][col]

                winner = max(votes, key=votes.get)
                row_letters += winner
                row_confidence.append(votes[winner] / scans)

            rows.append(row_letters)
            confidence.append(row_confidence)

        return rows, confidence

    def average_probs(self):
        scans = len(self.frames)
        avg = [[{} for _ in range(8)] for _ in range(8)]

        for _, _, probs in self.frames:
            for row in range(8):
                for col in range(8):
                    for letter, p in probs[row][col].items():
                        avg[row][col][letter] = avg[row][col].get(letter, 0.0) + p / scans

        return avg

    def apply_piece_limits(self, rows, confidence):
        probs = self.average_probs()
        grid = [list(line) for line in rows]
        confidence = [list(line) for line in confidence]
        tried = [[{grid[row][col]} for col in range(8)] for row in range(8)]   
        all_squares = [(row, col) for row in range(8) for col in range(8)]
        unsure = {(row, col) for row, col in all_squares if confidence[row][col] < MIN_CONFIDENCE}

        def squares_with(letter):
            return [(row, col) for row, col in all_squares if grid[row][col] == letter]

        def has_room(letter):
            return letter == "." or len(squares_with(letter)) < MAX_PIECES[letter.lower()]

        def next_choice(row, col):
            ranked = sorted(probs[row][col], key=probs[row][col].get, reverse=True)
            options = [letter for letter in ranked if letter not in tried[row][col] and has_room(letter)]
            if (row, col) in unsure:
                options = [letter for letter in options if letter != "."]
            return options[0] if options else "."

        def set_square(row, col, letter):
            grid[row][col] = letter
            tried[row][col].add(letter)
            confidence[row][col] = probs[row][col][letter]

        def best_piece_prob(square):
            row, col = square
            return max(p for letter, p in probs[row][col].items() if letter != ".")

        unsure_empty = [(row, col) for row, col in unsure if grid[row][col] == "."]
        for row, col in sorted(unsure_empty, key=best_piece_prob, reverse=True):
            letter = next_choice(row, col)
            if letter != ".":
                set_square(row, col, letter)

        changed = True
        while changed:
            changed = False
            for letter in "KQRBTPkqrbtp":
                squares = squares_with(letter)
                limit = MAX_PIECES[letter.lower()]
                if len(squares) <= limit:
                    continue
                changed = True
                squares.sort(key=lambda sq: probs[sq[0]][sq[1]][letter], reverse=True)
                for row, col in squares[limit:]:             
                    grid[row][col] = "."                     
                    set_square(row, col, next_choice(row, col))

        return ["".join(line) for line in grid], confidence


if __name__ == "__main__":
    Server().run()
