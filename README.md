# Generative AI from Scratch

Uma rede neural recorrente (RNN) de nível de caractere que aprende a
"continuar" um pequeno texto — o mesmo princípio por trás de LLMs como o
GPT, só que numa escala minúscula e sem Transformer: aqui a arquitetura é
uma RNN simples, implementada à mão.

## Estrutura

```text
char-rnn/
├── main.py    # corpus, loop de treino, demonstração de geração
├── rnn.py     # a classe CharRNN: forward, treino (BPTT), geração
└── README.md
```

## Executar

```bash
python main.py
```

O treino (4000 épocas) leva cerca de 20-30 segundos numa máquina comum —
sem GPU, sem numpy, só laços `for` e a biblioteca padrão.

## Como funciona

```text
caractere de entrada (one-hot)
        ↓
   estado oculto (a "memória" da rede ao longo do tempo)
        ↓
      softmax
        ↓
distribuição de probabilidade do próximo caractere
```

A cada passo, a rede recebe um caractere e produz uma distribuição de
probabilidade sobre qual caractere vem a seguir. Gerar texto novo é repetir
esse processo: pega o caractere gerado, alimenta de volta como entrada,
gera o próximo, e assim por diante (**geração autoregressiva** — o mesmo
princípio usado por LLMs de verdade, só que eles operam sobre *tokens*
em vez de caracteres, e usam Transformers em vez de uma RNN).

## Treino: Backpropagation Through Time (BPTT)

A rede é "desenrolada" por um trecho de texto (25 caracteres por vez), o
erro é calculado em cada posição, e o gradiente é propagado de trás para
frente por cada passo de tempo — acumulando a derivada de cada peso ao
longo de todo o trecho antes de atualizar. É a mesma ideia do
backpropagation comum, só que "através do tempo" por causa da recorrência.

## Por que gradient clipping importa

A primeira versão deste projeto **não tinha** gradient clipping, e o
resultado era treino instável (a perda melhorava e depois piorava do nada)
e texto gerado sem nenhuma estrutura reconhecível. RNNs vanilla são
conhecidas por sofrer de **gradientes explosivos**: em alguns trechos, o
gradiente acumulado ao longo do BPTT pode ficar enorme e destruir os pesos
num único passo de atualização.

A correção é limitar (fazer *clip*) cada gradiente individual a um
intervalo fixo (`[-2, 2]` aqui) antes de aplicar a atualização — veja
`_clip()` em `rnn.py`. É uma técnica padrão, real, usada em RNNs e LSTMs de
produção.

## Temperatura

`generate()` recebe um parâmetro `temperature` que controla o quão
"arriscada" é cada escolha de caractere:

- Temperatura baixa (ex: 0.3) → favorece fortemente a opção mais provável;
  texto mais repetitivo e "seguro".
- Temperatura alta (ex: 1.0+) → distribuição mais achatada; texto mais
  variado e mais propenso a erros.

Vale a pena editar `main.py` e testar diferentes valores para sentir o
efeito na prática — é o mesmo parâmetro que existe em praticamente todo
LLM de produção.

## Limitações propositais

- **Nível de caractere, não de token.** LLMs de verdade tokenizam em
  pedaços de palavras (subwords), o que captura significado com muito mais
  eficiência do que caractere por caractere.
- **RNN, não Transformer.** RNNs processam a sequência uma posição de cada
  vez e têm dificuldade para "lembrar" contextos longos. Transformers (via
  self-attention) resolvem isso olhando para toda a sequência de uma vez —
  é o próximo degrau natural depois de entender RNNs.
- **Corpus minúsculo.** Poucas centenas de caracteres — o suficiente para
  ver o princípio funcionando, mas não para gerar texto realmente original.

## Depois deste projeto

Esse é o ponto de partida natural para a trilha de IA generativa "de
verdade": embeddings → attention → Transformers → modelos de linguagem
maiores → fine-tuning. Entender esta RNN pequena e o BPTT na mão ajuda
bastante a entender o que uma Transformer resolve e por quê.
