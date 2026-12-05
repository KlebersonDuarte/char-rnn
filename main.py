"""
Demonstração de IA generativa do zero: uma RNN de nível de caractere que
aprende a "continuar" um pequeno texto sobre IA/programação.

Fluxo completo:
    tokenização (aqui, por caractere)
        -> rede recorrente (rnn.py)
        -> softmax
        -> amostragem
        -> geração autoregressiva (cada caractere gerado vira parte da
           entrada do próximo passo — é assim que um LLM "de verdade"
           também gera texto, só que com tokens em vez de caracteres e uma
           arquitetura Transformer em vez de uma RNN).

Execute com:
    python main.py
"""

import random

from rnn import CharRNN

CORPUS = (
    "python e uma linguagem de programacao. uma rede neural aprende padroes "
    "nos dados. machine learning aprende com exemplos. inteligencia "
    "artificial combina matematica algoritmos dados e computacao. "
)

SEQUENCE_LENGTH = 25   # quantos caracteres a rede "olha" de uma vez durante o treino
EPOCHS = 4000          # quantas vezes a rede treina em um trecho aleatório do corpus
PRINT_EVERY = 400


def train(model):
    ema_loss = None  # média móvel exponencial: uma leitura de perda muito
    # menos "nervosa" que o valor bruto, já que cada época treina em um
    # trecho aleatório diferente (alguns são naturalmente mais fáceis de
    # prever que outros).

    for epoch in range(1, EPOCHS + 1):
        start = random.randint(0, len(CORPUS) - SEQUENCE_LENGTH - 2)
        chunk = CORPUS[start:start + SEQUENCE_LENGTH]

        loss = model.train_on_text(chunk)
        ema_loss = loss if ema_loss is None else 0.99 * ema_loss + 0.01 * loss

        if epoch % PRINT_EVERY == 0:
            print(f"Época {epoch:5d} | perda: {loss:5.3f} | média: {ema_loss:5.3f}")


def main():
    model = CharRNN(CORPUS, hidden_size=24, learning_rate=0.02, grad_clip=2.0)

    print(f"Vocabulário: {model.vocab_size} caracteres distintos")
    print(f"Treinando por {EPOCHS} épocas em trechos de {SEQUENCE_LENGTH} caracteres...\n")

    train(model)

    print("\nTexto gerado a partir de diferentes começos (temperatura 0.6):\n")
    for seed in ["python ", "rede ", "machine ", "inteligencia "]:
        print(f"[{seed!r}] -> {model.generate(seed, length=160, temperature=0.6)}")
        print()

    print(
        "Experimente mudar `temperature` na chamada de generate(): valores "
        "menores (ex: 0.3) deixam o texto mais repetitivo e 'seguro'; "
        "valores maiores (ex: 1.0+) deixam mais variado e mais propenso a erros."
    )


if __name__ == "__main__":
    main()
