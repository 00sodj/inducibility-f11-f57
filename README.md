# Exact Inducibility and Stability for Two Split-Quasirandom 6-Vertex Graphs via Algebraic Flag Algebra Certification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902675.svg)](https://doi.org/10.5281/zenodo.24902675)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Self-contained exact $N=7$ algebraic flag algebra certificates over degree-5 number fields, standalone zero-trust verification scripts, pure-Python certificate-generation pipeline, and LaTeX manuscript bundle accompanying:

> **Exact Inducibility and Stability for Two Split-Quasirandom 6-Vertex Graphs via Algebraic Flag Algebra Certification**  
> **Author:** Zihan Yin (University of Electronic Science and Technology of China)  
> *Submitted to Journal of Combinatorial Theory, Series B — MSC 2020: `05C35`, `05C60`, `90C22`*  
> **Archival Research Data (Zenodo):** `https://doi.org/10.5281/zenodo.24902675`

---

## 1. Summary of Verified Results

1. **Resolution of Conjectures 4.2 ($F_{11}$) and 4.9 ($F_{57}$) of Bodnár–Gao–León–Liu–Pikhurko–Sun (`arXiv:2606.00290v4`)**:
   - **$F_{11} := (6, \{01, 03, 05, 15\}) \cong (K_3 + e) \sqcup \overline{K}_2$**: The exact inducibility constant is $\lambda_{F_{11}} \approx 0.12658311051173355631 \in \mathbb{Q}(\alpha_{11})$, where $\alpha_{11} \approx 0.12115013822476591246$ is the unique root in $(0.121150, 0.121151)$ of the irreducible quintic $m_{11}(x) = 54x^5 - 39x^4 + 384x^3 - 312x^2 + 90x - 7$, attained by the two-part split-quasirandom graphon $W(\beta_{11}, \alpha_{11})$ with $\beta_{11} \approx 0.49290076624039210926$.
   - **$F_{57} := (6, \{01, 03, 04, 05, 14, 15, 45\}) \cong (K_4 + e) \sqcup K_1$**: The exact inducibility constant is $\lambda_{F_{57}} \approx 0.12978727682509348375 \in \mathbb{Q}(\alpha_{57})$, where $\alpha_{57} \approx 0.12642524715750795561$ is the unique root in $(0.126425, 0.126426)$ of the irreducible quintic $m_{57}(x) = 162x^5 - 33x^4 + 248x^3 - 341x^2 + 142x - 13$, attained by $W(\beta_{57}, \alpha_{57})$ with $\beta_{57} \approx 0.66600535464008229936$.
2. **Strictly Interior Algebraic Certification via Max-Margin Reduced SDP & Sparse 161-Pivot Projection**:
   - Projecting onto an exact column-pivoted RREF basis of the forced kernel over $\mathbb{Q}(\alpha)$, removing the `3` stationary linear dependencies among the `164` split-graph equalities (exact rank `161`), and maximizing the interior margin (trace cap `50,000` for $F_{11}$, `500` for $F_{57}$) overcomes the conditioning barrier (minimum feasible trace $\approx 3939$ for $F_{11}$).
   - Initializing all `25,568` reduced upper-triangular entries to $2^{-32}$-dyadic rationals and solving a `161 × 161` linear correction over $\mathbb{Q}(\alpha)$ via block decomposition and Dixon $p$-adic lifting achieves $\|\Delta y\|_\infty \le 3.73 \times 10^{-9}$ ($F_{11}$) and $\le 3.17 \times 10^{-9}$ ($F_{57}$), keeping both exact JSON certificates compact (`4.79 MB` and `5.10 MB`).
3. **Zero-Trust Independent Certificate Verification (`src/verify_cert.py`, Zero Shared Generator Code)**:
   - Independently certifies theorem binding, irreducibility of $m_i(x)$, Sturm real-root isolation to width $< 2^{-240}$, strict $\alpha_i, \beta_i \in (0,1)$, completeness of the `1,044`-graph universe $\mathcal{F}^0_7$ via $\sum_{H \in \mathcal{F}^0_7} 7!/|\mathrm{Aut}(H)| = 2^{21}$, `90`-digit outward-rounded `mpmath.iv` $LDL^\mathsf{T}$ positive definiteness of all `39/39` reduced blocks and $(B^\tau)^\mathsf{T} B^\tau$, exact zero slack on `164/164` split graphs, and strictly positive slack on `880/880` non-split graphs.
   - **Verified margins**: minimum $LDL^\mathsf{T}$ pivot $\ge 9.501 \times 10^{-4}$ ($F_{11}$) and $\ge 1.248 \times 10^{-2}$ ($F_{57}$); minimum non-split slack $\ge 3.959 \times 10^{-3}$ ($F_{11}$) and $\ge 2.472 \times 10^{-2}$ ($F_{57}$). Runtime: `~58–62 s` per certificate on CPU.
4. **Uniqueness, Global Structural Stability & Exact Clique Structure $V_0$ (`src/verify_stability.py`)**:
   - Certifies in `< 1 s` that `block 0` ($\tau_1$) has exact co-rank `2` ($r_0 = 18, d_0 = 20$) for both $F_{11}$ and $F_{57}$, that the bivariate vertex-density polynomial $q_F(x_0, x_1)$ attains its global maximum $\lambda_F$ on $[0, \beta] \times [0, 1-\beta]$ uniquely at $(\beta, (1-\beta)\alpha)$ and $(\beta\alpha, 0)$ (remainder gap $\ge 3.92 \times 10^{-6}$ over `188` leaf / `383` evaluated boxes for $F_{11}$; $\ge 9.55 \times 10^{-7}$ over `288` leaf / `582` evaluated boxes for $F_{57}$), and that the clique edge-addition polynomial satisfies $d_{F,0}(q) \ge 4.54 \times 10^{-2}$ ($F_{11}$) and $\ge 7.499 \times 10^{-2}$ ($F_{57}$) on $[0, \alpha + 0.005]$.

| Metric | $F_{11}$ (Conj. 4.2) | $F_{57}$ (Conj. 4.9) |
|---|---|---|
| Exact certificate file | `certs/F11_N7_exact.json` (`4.79 MB`) | `certs/F57_N7_exact.json` (`5.10 MB`) |
| Max-margin trace cap $C_{\mathrm{tr}}$ | `50,000` | `500` |
| Pivot system condition number $\kappa_2$ | `5,795` | `7,429` |
| Exact correction norm $\|\Delta y\|_\infty$ | $\le 3.73 \times 10^{-9}$ | $\le 3.17 \times 10^{-9}$ |
| Min. $LDL^\mathsf{T}$ pivot (all `39` blocks) | $\ge 9.501 \times 10^{-4}$ | $\ge 1.248 \times 10^{-2}$ |
| Block `0` ($\tau_1$) exact co-rank | `2` ($r_0=18, d_0=20$) | `2` ($r_0=18, d_0=20$) |
| Split `7`-graphs with exact zero slack | `164 / 164` | `164 / 164` |
| Non-split `7`-graphs with positive slack | `880 / 880` ($\ge 3.959 \times 10^{-3}$) | `880 / 880` ($\ge 2.472 \times 10^{-2}$) |
| Stability gap $\lambda_F - q_F$ outside $U_0 \cup U_1$ | $\ge 3.92 \times 10^{-6}$ (`188` / `383` boxes) | $\ge 9.55 \times 10^{-7}$ (`288` / `582` boxes) |
| Clique bound $\min_{q \in [0,\alpha+0.005]} d_{F,0}(q)$ | $\ge 4.54 \times 10^{-2}$ | $\ge 7.499 \times 10^{-2}$ |

---

## 2. Repository Layout

```text
inducibility-f11-f57/
├── README.md                              # Project overview, reproduction guide, and citation
├── LICENSE                                # MIT License and third-party references notice
├── CITATION.cff                           # Citation File Format 1.2.0 metadata (GitHub cite widget)
├── SHA256SUMS.json                        # Cryptographic SHA-256 manifest (Zenodo v1 byte parity)
├── requirements.txt                       # Minimal verification deps + optional SDP generation deps
├── .gitattributes                         # Exact-byte EOL preservation (`* -text`) for checksum parity
├── .gitignore                             # Local environment, cache, and LaTeX build ignores
├── certs/
│   ├── F11_N7_exact.json                  # Exact N=7 Q(alpha_11) flag algebra certificate (4.79 MB)
│   └── F57_N7_exact.json                  # Exact N=7 Q(alpha_57) flag algebra certificate (5.10 MB)
├── paper/
│   ├── main.tex                           # JCTB manuscript LaTeX source (with TikZ Fig. 1)
│   ├── references.bib                     # BibTeX bibliography
│   ├── manuscript.pdf                     # Compiled manuscript PDF (clean Overleaf build)
│   └── overleaf_manuscript.zip            # Ready-to-compile Overleaf source bundle
├── src/
│   ├── __init__.py                        # Package initializer
│   ├── verify_cert.py                     # Standalone zero-trust certificate verifier (no generator imports)
│   ├── verify_stability.py                # Standalone verifier for co-rank 2, q_F uniqueness & d_{F,0} > 0
│   ├── flag_engine.py                     # Pure-Python N=7 flag algebra product tensor engine
│   ├── graphon_exact.py                   # Exact Q(alpha) split-quasirandom graphon & forced-kernel arithmetic
│   ├── sdp_solver.py                      # Reduced SDP formulation and Clarabel interface
│   └── exact_round.py                     # Max-margin reduced SDP, RREF basis transfer & 161-pivot Dixon lift
├── scripts/
│   ├── generate_certificates.py           # End-to-end certificate generation script from scratch
│   └── run_killswitch.py                  # Phase-1 control (F_2, F_7) and relaxation diagnostics
└── tests/
    ├── test_verify_cert.py                # 5-case dual-certificate & adversarial tampering regression suite
    └── test_phase1.py                     # 4-case flag-product, moment-identity & F_2/F_7 control test suite
```

---

## 3. System Requirements

- **Independent Zero-Trust Verification (`verify_cert.py`, `verify_stability.py`, `test_verify_cert.py`)**: Python `>= 3.10` (tested on Python `3.13.12`) with only `sympy>=1.14.0`, `mpmath>=1.3.0`, and `networkx>=3.0`. **No SDP solver, SageMath, or GPU is required.** Runs fully offline after installation (`~60 s` per certificate + `< 1 s` for stability certification).
- **Certificate Regeneration from Scratch (`scripts/generate_certificates.py`, `tests/test_phase1.py`)**: Additionally requires `numpy>=2.0`, `scipy>=1.14`, `cvxpy>=1.6`, and `clarabel>=0.10` (listed in `requirements.txt`). Tested with `sympy==1.14.0`, `mpmath==1.3.0`, `networkx==3.7`, `cvxpy==1.9.4`, and `clarabel==0.11.1`.

---

## 4. One-Command Reproduction Guide

Run all commands from the repository root (`inducibility-f11-f57/`). Setting `PYTHONDONTWRITEBYTECODE=1` and `python -B` keeps the working tree clean.

### Step A: Verify Archive Integrity & Run Zero-Trust Verification Suite

**Linux / macOS (bash):**
```bash
export PYTHONDONTWRITEBYTECODE=1
python3 -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)}/{len(s)} archived artifacts')"

python3 -m pip install sympy mpmath networkx
python3 -B src/verify_cert.py --expected-case F11 certs/F11_N7_exact.json
python3 -B src/verify_cert.py --expected-case F57 certs/F57_N7_exact.json
python3 -B src/verify_stability.py certs/F11_N7_exact.json certs/F57_N7_exact.json
python3 -B tests/test_verify_cert.py
```

**Windows (PowerShell):**
```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
python -B -c "import hashlib, json; s=json.load(open('SHA256SUMS.json')); bad=[k for k,v in s.items() if hashlib.sha256(open(k,'rb').read()).hexdigest()!=v]; assert not bad, bad; print(f'Verified {len(s)}/{len(s)} archived artifacts')"

python -m pip install sympy mpmath networkx
python -B src/verify_cert.py --expected-case F11 certs/F11_N7_exact.json
python -B src/verify_cert.py --expected-case F57 certs/F57_N7_exact.json
python -B src/verify_stability.py certs/F11_N7_exact.json certs/F57_N7_exact.json
python -B tests/test_verify_cert.py
```

> **Checksum Note:** `SHA256SUMS.json` preserves the exact cryptographic digests of all `14` frozen code, test, requirements, and exact-certificate files archived in Zenodo v1 (`10.5281/zenodo.24902675`) byte-for-byte — including `certs/F11_N7_exact.json` (`5631e254...`) and `certs/F57_N7_exact.json` (`b23fdf91...`) — together with the `4` manuscript files in `paper/`.

### Step B: Run Phase-1 Flag Algebra Engine & Control Tests (Optional)

Verifies exact `N=7` product tensors against brute-force random host graphs, exact $\mathbb{Q}(\alpha)$ moment identities across all `39` types, and the $F_2$ / $F_7$ numerical controls (requires full `requirements.txt`):

```bash
python3 -m pip install -r requirements.txt
python3 -B tests/test_phase1.py
```

### Step C: Regenerate Both Exact Certificates from Scratch (Optional)

Rebuilds the `N=7` flag algebra cache under `cache/`, solves the max-margin reduced SDPs via Clarabel, performs the `161`-pivot exact Dixon lifting over $\mathbb{Q}(\alpha)$, and re-writes `certs/F11_N7_exact.json` and `certs/F57_N7_exact.json`:

```bash
python3 -B scripts/generate_certificates.py
```

---

## 5. Citation & Licensing

- **License**: Source code and exact certificates in this repository are distributed under the [MIT License](LICENSE). Third-party references (`arXiv:2606.00290v4`) and Python dependencies remain subject to their respective upstream terms.
- **Archival DOI**: [`10.5281/zenodo.24902675`](https://doi.org/10.5281/zenodo.24902675)
- **Contact**: Zihan Yin (`2024080910001@std.uestc.edu.cn`), University of Electronic Science and Technology of China, Chengdu 611731, China.
- **BibTeX**:

```bibtex
@dataset{Yin2026InducibilityF11F57,
  author       = {Yin, Zihan},
  title        = {Supplementary Code and Exact Algebraic Certificates for ``Exact Inducibility and Stability for Two Split-Quasirandom 6-Vertex Graphs via Algebraic Flag Algebra Certification''},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.24902675},
  url          = {https://doi.org/10.5281/zenodo.24902675},
  note         = {Reproducibility archive accompanying manuscript submitted to Journal of Combinatorial Theory, Series B. MSC 2020: 05C35, 05C60, 90C22}
}
```
