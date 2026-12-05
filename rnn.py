"""
Rede neural recorrente (RNN) de nível de caractere, implementada do zero.

Sem PyTorch, TensorFlow, Keras ou qualquer framework de deep learning — só
`math` e `random` da biblioteca padrão. A ideia é entender, passo a passo,
como um modelo generativo de texto funciona por baixo do capô:

    caractere de entrada (em one-hot)
        -> estado oculto (a "memória" da rede ao longo do tempo)
        -> softmax sobre o vocabulário
        -> distribuição de probabilidade do próximo caractere

O treino usa Backpropagation Through Time (BPTT): a rede é "desenrolada" por
um trecho de texto, o erro é calculado a cada posição, e o gradiente é
propagado de trás para frente por cada passo de tempo, acumulando a derivada
de cada peso ao longo de todo o trecho antes de atualizar.
"""

import math
import random


def softmax(values):
    """Converte uma lista de números (logits) em uma distribuição de
    probabilidade que soma 1. Subtrair o maior valor antes de exponenciar é
    só por estabilidade numérica — evita `math.exp` estourar com valores
    grandes; o resultado matemático é o mesmo."""
    biggest = max(values)
    exps = [math.exp(v - biggest) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def random_matrix(rows, cols, scale=0.08):
    return [[random.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def zero_matrix(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


class CharRNN:
    """RNN simples: entrada -> camada oculta recorrente -> saída (softmax).

    Três matrizes de pesos:
        Wxh — entrada atual        -> estado oculto
        Whh — estado oculto (t-1)  -> estado oculto (t)   (isso dá "memória")
        Why — estado oculto        -> saída (logits sobre o vocabulário)

    O vocabulário (quais caracteres existem) é aprendido a partir do próprio
    texto de treino passado no construtor.
    """

    def __init__(self, corpus_text, hidden_size=24, learning_rate=0.02, grad_clip=2.0):
        self.chars = sorted(set(corpus_text))
        self.char_to_index = {ch: i for i, ch in enumerate(self.chars)}
        self.index_to_char = {i: ch for ch, i in self.char_to_index.items()}
        self.vocab_size = len(self.chars)

        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        # Sem isso, é fácil a rede "explodir" (pesos crescendo sem controle)
        # em trechos raros ou no começo do treino, quando os pesos ainda são
        # aleatórios — o sintoma é a perda (loss) piorar do nada depois de
        # melhorar, e o texto gerado virar ruído sem nenhuma estrutura.
        self.grad_clip = grad_clip

        self.Wxh = random_matrix(hidden_size, self.vocab_size)
        self.Whh = random_matrix(hidden_size, hidden_size)
        self.Why = random_matrix(self.vocab_size, hidden_size)
        self.bh = [0.0] * hidden_size
        self.by = [0.0] * self.vocab_size

    def _one_hot(self, char):
        vector = [0.0] * self.vocab_size
        vector[self.char_to_index[char]] = 1.0
        return vector

    def _clip(self, value):
        return max(-self.grad_clip, min(self.grad_clip, value))

    def _step(self, one_hot_input, previous_hidden):
        """Um passo de tempo: calcula o novo estado oculto e a distribuição
        de probabilidade sobre o próximo caractere."""
        H, V = self.hidden_size, self.vocab_size

        hidden = [
            math.tanh(
                self.bh[i]
                + sum(self.Wxh[i][j] * one_hot_input[j] for j in range(V))
                + sum(self.Whh[i][j] * previous_hidden[j] for j in range(H))
            )
            for i in range(H)
        ]

        logits = [
            self.by[i] + sum(self.Why[i][j] * hidden[j] for j in range(H))
            for i in range(V)
        ]

        return hidden, softmax(logits)

    def train_on_text(self, text_chunk):
        """Um passo de treino completo (forward + BPTT + atualização dos
        pesos) sobre um pequeno trecho de texto. Retorna a perda
        (cross-entropy média) do trecho — quanto menor, melhor a rede está
        prevendo o próximo caractere."""
        H, V = self.hidden_size, self.vocab_size

        input_vectors = [self._one_hot(c) for c in text_chunk[:-1]]
        target_indices = [self.char_to_index[c] for c in text_chunk[1:]]

        # --- forward: desenrola a rede por todo o trecho, guardando cada
        # estado oculto e cada distribuição de probabilidade prevista ---
        hidden_states = [[0.0] * H]
        probabilities = []

        for x in input_vectors:
            hidden, probs = self._step(x, hidden_states[-1])
            hidden_states.append(hidden)
            probabilities.append(probs)

        # --- backward (BPTT): percorre o trecho de trás para frente,
        # acumulando o gradiente de cada peso a cada passo de tempo ---
        dWxh = zero_matrix(H, V)
        dWhh = zero_matrix(H, H)
        dWhy = zero_matrix(V, H)
        dbh = [0.0] * H
        dby = [0.0] * V
        dh_next = [0.0] * H
        total_loss = 0.0

        for t in reversed(range(len(input_vectors))):
            target = target_indices[t]

            # Gradiente da cross-entropy em relação aos logits de saída:
            # é simplesmente (probabilidade prevista - alvo em one-hot).
            dy = probabilities[t][:]
            dy[target] -= 1
            total_loss -= math.log(max(probabilities[t][target], 1e-12))

            for i in range(V):
                dby[i] += dy[i]
                for j in range(H):
                    dWhy[i][j] += dy[i] * hidden_states[t + 1][j]

            # Gradiente que chega ao estado oculto deste passo: parte vem da
            # saída deste mesmo instante, parte vem "do futuro" (dh_next,
            # propagado através de Whh) — é essa segunda parte que faz o
            # BPTT ser diferente de uma rede sem recorrência.
            dh = dh_next[:]
            for j in range(H):
                dh[j] += sum(self.Why[i][j] * dy[i] for i in range(V))

            # Derivada da tanh: d/dx tanh(x) = 1 - tanh(x)^2
            d_raw = [(1 - hidden_states[t + 1][i] ** 2) * dh[i] for i in range(H)]

            for i in range(H):
                dbh[i] += d_raw[i]
                for j in range(V):
                    dWxh[i][j] += d_raw[i] * input_vectors[t][j]
                for j in range(H):
                    dWhh[i][j] += d_raw[i] * hidden_states[t][j]

            # Propaga o gradiente para o passo de tempo anterior.
            dh_next = [
                sum(self.Whh[i][j] * d_raw[i] for i in range(H)) for j in range(H)
            ]

        # --- gradiente descendente, com clipping em cada gradiente
        # individual antes de aplicar (ver comentário no __init__) ---
        for i in range(H):
            for j in range(V):
                self.Wxh[i][j] -= self.learning_rate * self._clip(dWxh[i][j])
            for j in range(H):
                self.Whh[i][j] -= self.learning_rate * self._clip(dWhh[i][j])
            self.bh[i] -= self.learning_rate * self._clip(dbh[i])

        for i in range(V):
            for j in range(H):
                self.Why[i][j] -= self.learning_rate * self._clip(dWhy[i][j])
            self.by[i] -= self.learning_rate * self._clip(dby[i])

        return total_loss / len(input_vectors)

    def generate(self, seed_text, length=200, temperature=0.6):
        """Gera texto novo, caractere por caractere, continuando `seed_text`.

        `temperature` controla o quão "arriscada" é cada escolha: valores
        baixos (ex: 0.3) favorecem fortemente a opção mais provável (texto
        mais repetitivo e "seguro"); valores altos (ex: 1.2) achatam a
        distribuição e deixam a geração mais variada — e mais propensa a
        erros. É a mesma ideia usada em LLMs modernos.
        """
        hidden = [0.0] * self.hidden_size

        for char in seed_text:
            hidden, _ = self._step(self._one_hot(char), hidden)

        output = seed_text
        last_char = seed_text[-1]

        for _ in range(length):
            hidden, _ = self._step(self._one_hot(last_char), hidden)

            scaled_logits = [
                (
                    self.by[i]
                    + sum(self.Why[i][j] * hidden[j] for j in range(self.hidden_size))
                )
                / temperature
                for i in range(self.vocab_size)
            ]
            probabilities = softmax(scaled_logits)

            # Amostragem por roleta: sorteia um número entre 0 e 1 e percorre
            # a distribuição acumulada até ultrapassá-lo.
            roll = random.random()
            cumulative = 0.0
            chosen_index = self.vocab_size - 1
            for index, probability in enumerate(probabilities):
                cumulative += probability
                if roll <= cumulative:
                    chosen_index = index
                    break

            last_char = self.index_to_char[chosen_index]
            output += last_char

        return output
