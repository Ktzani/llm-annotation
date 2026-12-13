#!/usr/bin/env python3
"""Diagnóstico do voto minoritário por documento. Requer Python 3.10+ e NumPy.

    python3 Catizani_voto_minoritario.py votos.csv -o diagnostico.csv
    python3 Catizani_voto_minoritario.py votos.csv --permutations 999 --seed 42
    python3 Catizani_voto_minoritario.py --self-test

Entrada CSV UTF-8, uma linha por documento, com cabeçalho
    dataset,doc_id,reference,qwen,deepseek,llama
    Books,ex1,romance,poetry,poetry,romance

Rótulos são strings, sem espaços nas pontas. Vazio ou -1 é inválido.
Use a mesma codificação para referência e votos. Não repita textos por fold.
As contagens de exclusão são disjuntas. Primeiro verifica-se a referência.

Saída CSV em stdout ou no arquivo indicado. Para cada base há dois controles
de permutação, por maioria M e por M junto com a identidade de quem diverge.
As proporções usam escala 0–1. Campo vazio indica medida indefinida ou teste
desligado. Nos casos 2×1 válidos, m é a minoria e y é a referência.
  lift = P(m=y) menos a esperança de P(m=y) sob a permutação.
  recuperacao = P(m=y | M difere de y). O conjunto de doadores de m continua
  sendo o de TODOS os 2×1 válidos do estrato, inclusive os em que M=y.
  brier_perm_menos_real compara os alvos de treino (2/3 para M e 1/3 para m)
  a y com o Brier somado sobre classes. É uma diferença em esperança.
  p_unilateral testa excesso de coincidências sob permutabilidade no estrato.
  É um único teste por linha. Os dois lifts usam o mesmo número de acertos
  e denominadores fixos. Os p-valores não têm ajuste por múltiplos testes.

Este diagnóstico compara votos com a referência, que também pode conter erros.
O efeito no classificador exige treino separado. Nesse experimento, permute m
apenas entre os documentos de treino de cada fold, sem usar a referência.
"""
import argparse
import csv
import hashlib
import itertools
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MODELOS = ("qwen", "deepseek", "llama")
COLUNAS = ("dataset", "doc_id", "reference", *MODELOS)
INVALIDOS = {"", "-1"}
CONTROLES = ("maioria", "maioria_dissidente")


def ler(arquivo):
    bases = defaultdict(dict)
    leitor = csv.DictReader(arquivo, strict=True)
    campos = leitor.fieldnames or []
    if len(campos) != len(set(campos)) or not set(COLUNAS).issubset(campos):
        raise ValueError("Confira o cabeçalho. Colunas exigidas: " + ",".join(COLUNAS))
    for linha in leitor:
        if None in linha or None in linha.values():
            raise ValueError(f"Linha {leitor.line_num} com número incorreto de campos")
        base, doc, y, *votos = (linha[c].strip() for c in COLUNAS)
        if not base or not doc:
            raise ValueError(f"Linha {leitor.line_num} sem dataset ou doc_id")
        if doc in bases[base]:
            raise ValueError(f"Documento duplicado em {base}: {doc}")
        bases[base][doc] = (y, votos)
    if not bases:
        raise ValueError("O CSV não contém documentos")
    return bases


def separar(docs):
    cont = dict(n_total=len(docs), n_ref_invalida=0, n_voto_invalido=0,
                n_3x0=0, n_1x1x1=0)
    pares = []
    for doc in sorted(docs):
        y, votos = docs[doc]
        if y in INVALIDOS:
            cont["n_ref_invalida"] += 1
        elif INVALIDOS.intersection(votos):
            cont["n_voto_invalido"] += 1
        elif len(set(votos)) == 1:
            cont["n_3x0"] += 1
        elif len(set(votos)) == 3:
            cont["n_1x1x1"] += 1
        else:
            (maior, _), (menor, _) = Counter(votos).most_common()
            pares.append((maior, menor, y, MODELOS[votos.index(menor)]))
    return cont, pares


def razao(a, b):
    return a / b if b else None


def diagnostico(pares, controle, repeticoes, rng):
    # O agrupamento não consulta y. Cada exemplo pode receber o próprio voto.
    grupos = defaultdict(list)
    for maior, menor, y, dissidente in pares:
        chave = maior if controle == "maioria" else (maior, dissidente)
        grupos[chave].append((menor, y))

    n = len(pares)
    erros = sum(maior != y for maior, _, y, _ in pares)
    acertos = sum(menor == y for _, menor, y, _ in pares)
    esperado = mudancas = 0.0
    simulados = np.zeros(repeticoes, dtype=np.int64)
    informativos = 0
    for grupo in grupos.values():
        mins, refs = zip(*grupo)
        a, b = Counter(mins), Counter(refs)
        k = len(grupo)
        # Cada posição recebe a classe c com probabilidade a[c]/k.
        esperado += sum(a[c] * b[c] for c in a) / k
        mudancas += k - sum(v * v for v in a.values()) / k
        if len(a) == 1 or len(b) == 1 or a.keys().isdisjoint(b):
            # O número de coincidências é invariante neste estrato.
            simulados += sum(m == y for m, y in grupo)
            continue
        informativos += 1
        if repeticoes:
            cod = {c: i for i, c in enumerate(dict.fromkeys(mins + refs))}
            m = np.array([cod[c] for c in mins], dtype=np.int32)
            y = np.array([cod[c] for c in refs], dtype=np.int32)
            for i in range(repeticoes):
                simulados[i] += np.count_nonzero(rng.permutation(m) == y)

    p = None
    if n and repeticoes:
        p = (1 + int(np.count_nonzero(simulados >= acertos))) / (1 + repeticoes)
    excesso = acertos - esperado
    # Ao permutar, a norma do alvo e a massa em M ficam fixas.
    # A mudança no termo linear do Brier é 2 vezes a massa de 1/3.
    return dict(
        n_2x1=n, n_maioria_diverge=erros, n_minoria_ref=acertos,
        p_maioria_ref=razao(n - erros, n), p_minoria_ref=razao(acertos, n),
        p_nenhuma_ref=razao(erros - acertos, n),
        p_minoria_ref_perm=razao(esperado, n), lift=razao(excesso, n),
        recuperacao=razao(acertos, erros), recuperacao_perm=razao(esperado, erros),
        lift_recuperacao=razao(excesso, erros),
        brier_perm_menos_real=razao(2 * excesso, 3 * n),
        fracao_esperada_alterada=razao(mudancas, n),
        n_estratos=len(grupos), n_estratos_informativos=informativos,
        p_unilateral=p,
    )


def resultados(bases, repeticoes, semente):
    for nome in sorted(bases):
        cont, pares = separar(bases[nome])
        for controle in CONTROLES:
            # O resultado independe da ordem das linhas e das outras bases.
            chave = f"{semente}|{controle}|{nome}".encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(chave).digest(), "big"))
            medidas = diagnostico(pares, controle, repeticoes, rng)
            yield dict(dataset=nome, controle=controle, **cont, **medidas,
                       permutacoes=repeticoes, semente=semente)


def autoteste():
    from io import StringIO

    def conferir(teste):
        if not teste:
            raise AssertionError("Falha no autoteste")

    fonte = ",".join(COLUNAS) + """
D,1,B,A,A,B
D,2,C,A,A,C
D,3,A,B,A,A
D,4,B,D,A,A
D,5,A,B,A,B
D,6,C,B,A,B
D,7,B,C,B,B
D,8,-1,A,A,A
D,9,A,A,A,
D,10,C,A,B,C
D,11,B,A,A,A
"""
    bases = ler(StringIO(fonte))
    cont, pares = separar(bases["D"])
    conferir(list(cont.values()) == [11, 1, 1, 1, 1] and len(pares) == 7)
    try:
        ler(StringIO(fonte + "D,1,A,A,A,A\n"))
    except ValueError as erro:
        conferir("duplicado" in str(erro))
    else:
        raise AssertionError("Duplicata não rejeitada")

    def brier(ms):
        return sum((2/3 * (c == M) + 1/3 * (c == m) - (c == y)) ** 2
                   for (M, _, y, _), m in zip(pares, ms) for c in "ABCD") / len(pares)

    original = [p[1] for p in pares]
    for controle, blocos in zip(CONTROLES, [((0, 1, 2, 3), (4, 5, 6)),
                                            ((0, 1), (2, 3), (4, 5), (6,))]):
        exatos = []
        for perm in itertools.product(*(itertools.permutations(b) for b in blocos)):
            ms = [original[i] for bloco in perm for i in bloco]
            ac = sum(m == p[2] for m, p in zip(ms, pares))
            trocas = sum(m != o for m, o in zip(ms, original))
            exatos.append([ac/7, ac/5, trocas/7, brier(ms) - brier(original)])
        r = diagnostico(pares, controle, 99, np.random.default_rng(42))
        conferir(r["n_minoria_ref"] == 3 and r["n_maioria_diverge"] == 5)
        np.testing.assert_allclose(
            [r["p_minoria_ref_perm"], r["recuperacao_perm"],
             r["fracao_esperada_alterada"], r["brier_perm_menos_real"]],
            np.mean(exatos, axis=0), atol=1e-12)
        conferir(math.isclose(r["lift_recuperacao"], r["lift"] * 7/5))
    rng = np.random.default_rng(42)
    vazio = diagnostico([], "maioria", 9, rng)
    conferir(vazio["lift"] is None and vazio["p_unilateral"] is None)
    fixo = diagnostico([pares[2]], "maioria", 9, rng)
    conferir(fixo["recuperacao"] is None and fixo["p_unilateral"] == 1)
    conferir(list(resultados(bases, 99, 42)) == list(resultados(bases, 99, 42)))
    print("Autoteste aprovado. Esperanças e Brier conferidos por enumeração exata.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("entrada", type=Path, nargs="?")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--permutations", type=int, default=999, help="Padrão 999. Use 0 para desligar o teste.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return autoteste()
    if not args.entrada or args.permutations < 0:
        parser.error("Indique um CSV de entrada e uma quantidade não negativa de permutações")
    try:
        if args.output and args.output.exists() and args.output.samefile(args.entrada):
            parser.error("Escolha um arquivo de saída diferente da entrada")
        with args.entrada.open(encoding="utf-8-sig", newline="") as f:
            linhas = list(resultados(ler(f), args.permutations, args.seed))

        def salvar(destino):
            escritor = csv.DictWriter(destino, fieldnames=list(linhas[0]), lineterminator="\n")
            escritor.writeheader()
            for linha in linhas:
                escritor.writerow({k: format(v, ".10g") if isinstance(v, float) else v
                                   for k, v in linha.items()})

        if args.output:
            with args.output.open("w", encoding="utf-8", newline="") as f:
                salvar(f)
        else:
            salvar(sys.stdout)
    except (ValueError, csv.Error, OSError) as erro:
        parser.error(str(erro))


if __name__ == "__main__":
    main()
