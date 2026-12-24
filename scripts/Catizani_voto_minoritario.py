#!/usr/bin/env python3
"""Per-document minority vote diagnostic. Requires Python 3.10+ and NumPy.

    python3 Catizani_voto_minoritario.py votos.csv -o diagnostico.csv
    python3 Catizani_voto_minoritario.py votos.csv --permutations 999 --seed 42
    python3 Catizani_voto_minoritario.py --self-test

Input: UTF-8 CSV, one row per document, with header
    dataset,doc_id,reference,qwen,deepseek,llama
    Books,ex1,romance,poetry,poetry,romance

Labels are strings with no surrounding spaces. Empty or -1 is invalid.
Use the same encoding for reference and votes. Do not repeat texts per fold.
Exclusion counts are disjoint. The reference is checked first.

Output CSV on stdout or in the given file. Each dataset gets two permutation
controls: by majority M, and by M together with the identity of the dissenter.
Proportions use a 0–1 scale. An empty field means an undefined measure or a
disabled test. In valid 2×1 cases, m is the minority and y is the reference.
  lift = P(m=y) minus the expectation of P(m=y) under the permutation.
  recuperacao = P(m=y | M differs from y). The donor set for m is still
  that of ALL valid 2×1 cases in the stratum, including those where M=y.
  brier_perm_menos_real compares the training targets (2/3 for M and 1/3 for m)
  to y via the Brier score summed over classes. It is a difference in expectation.
  p_unilateral tests for excess matches under exchangeability in the stratum.
  It is a single test per row. Both lifts use the same number of hits
  and fixed denominators. The p-values are not adjusted for multiple testing.

This diagnostic compares votes with the reference, which may also have errors.
The effect on the classifier requires separate training. In that experiment,
permute m only among each fold's training documents, without the reference.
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
    # Grouping does not look at y. Each example may receive its own vote.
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
        # Each position receives class c with probability a[c]/k.
        esperado += sum(a[c] * b[c] for c in a) / k
        mudancas += k - sum(v * v for v in a.values()) / k
        if len(a) == 1 or len(b) == 1 or a.keys().isdisjoint(b):
            # The number of matches is invariant in this stratum.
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
    # When permuting, the target norm and the mass on M stay fixed.
    # The change in the Brier linear term is 2 times the 1/3 mass.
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
            # The result does not depend on row order or on the other datasets.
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
