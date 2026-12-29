# Residue-class representing binary detecting matrices for arbitrary alphabet sizes

[Preprint (PDF)](detecting.pdf) · [LaTeX source](detecting.tex) · [Finite checks](verify.py) · [Checksums](SHA256SUMS)

30 December 2026 · Anonymous AI-assisted preprint · Version 1.9.0

A binary matrix specifies a list of subsets. Each observation is the ordinary integer sum of the inputs in one subset. In Lindström's residue-class representing family, $m$ principal columns form an invertible block $U$. Sums of the other columns, with coefficients from $0$ to $D-1$, must be distinct modulo $U\mathbb Z^m$.

Let $R_{\mathrm{res}}(m,D)$ denote the maximum number of additional columns in this family. Write $P(m)=\tfrac12 m\log_2(m/4)$. Theorem 1 proves that there are $\epsilon_m\to0$ and an absolute constant $C$ such that every integer $D\ge2$ satisfies

$$
\left\lfloor\frac{P(m)-\epsilon_m m}{\log_2D}\right\rfloor
\le R_{\mathrm{res}}(m,D)
\le \left\lfloor\frac{P(m)+C\log_2(2m)}{\log_2D}\right\rfloor .
$$

In particular, the maximum total column count for this family at $D=2$ is $\tfrac12m\log_2m+o(m)$ along all row counts. The proof gives deterministic construction and decoding with polynomial bit complexity in $m$ and $\log D$ on the input box.

For unrestricted detecting matrices the construction gives a lower bound. Corollary 8 states the matching precision available for growing alphabets. The second term for polynomial alphabets in that corollary applies only to the residue-class representing family. The floors in the theorem can differ near a rounding threshold.

## Reproduce the finite checks

Run the following command in the directory containing the files, with Python 3.10 or later. Only the standard library is used. Assertions must remain enabled.

~~~sh
python -I -S -B verify.py
~~~

Compare the output with [verify.stdout.txt](verify.stdout.txt). The checks cover the following cases.

- The Walsh construction on 13 matrices, with 467 full input vectors and 768 additional weight tests.
- A negative control in which the same 16-by-17 matrix accepts the 81-symbol alphabet but has a collision at 82 symbols.
- The scalar construction in 135 chain tests with 1,569 nonzero companion coefficients.
- The nested construction on three binary matrices of sizes 512 by 720, 512 by 696 and 1,024 by 1,284. These tests recover 18 input vectors in total, including signed principal inputs.

The script checks finite instances of Sections 2–4. The asymptotic estimates, the prime-based construction in Section 6 and the unrestricted upper bound are proved in the paper and do not rely on these tests. Section 6 cites Dusart's prime interval estimate and proves the order estimate needed from a matrix of Prajapati.

## Rebuild the preprint

With Tectonic and its TeX resources available locally, run

~~~sh
mkdir build
tectonic --untrusted --only-cached --keep-logs --outdir build detecting.tex
~~~

The supplied PDF was built with Tectonic 0.17.0. The SHA-256 manifest covers all distributed files except itself. Rebuilt PDF metadata can differ.

AI assistance included mathematical development, drafting and verification. Review has been internal only. There has been no external peer review or formal verification. No priority claim is made.
