# Literatura

PDF-ovi radova nisu u repozitoriju. Za svaki je ovdje link na izdavača ili arXiv.

## Po čemu je pisan kod

Kod je pisan iz opisa u radovima. Ništa nije kopirano iz biblioteka.

| Šta | Rad | Gdje u kodu |
| --- | --- | --- |
| Uređivanje minimalnim stepenom | P. Amestoy, T. Davis, I. Duff: *An Approximate Minimum Degree Ordering Algorithm*, SIAM J. Matrix Anal. Appl. 17(4), 1996. [doi](https://doi.org/10.1137/S0895479894278952) | `src/cholesky/amd_order.cpp` |
| Nested dissection | A. George: *Nested Dissection of a Regular Finite Element Mesh*, SIAM J. Numer. Anal. 10(2), 1973. [doi](https://doi.org/10.1137/0710032) | `src/cholesky/nested_dissection.cpp` |
| Separatori na više nivoa | G. Karypis, V. Kumar: *A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs*, SIAM J. Sci. Comput. 20(1), 1998. [doi](https://doi.org/10.1137/S1064827595287997) | isto |
| Popravljanje separatora | B. Hendrickson, E. Rothberg: *Improving the Run Time and Quality of Nested Dissection Ordering*, SIAM J. Sci. Comput. 20(2), 1998 | isto |
| Lokalna pretraga | C. Fiduccia, R. Mattheyses: *A Linear-Time Heuristic for Improving Network Partitions*, DAC 1982 | isto |
| Nested dissection i minimalni stepen zajedno (halo) | F. Pellegrini, J. Roman, P. Amestoy: *Hybridizing Nested Dissection and Halo Approximate Minimum Degree for Efficient Sparse Matrix Ordering*, Concurrency: Practice and Experience 12(2–3), 2000. [doi](https://doi.org/10.1002/%28SICI%291096-9128%28200002/03%2912%3A2/3%3C69%3A%3AAID-CPE472%3E3.0.CO%3B2-W) | `src/cholesky/amd_order.cpp`, `nested_dissection.cpp` |
| Eliminaciono stablo | J. Liu: *The Role of Elimination Trees in Sparse Factorization*, SIAM J. Matrix Anal. Appl. 11(1), 1990. [doi](https://doi.org/10.1137/0611010) | `src/cholesky/symbolic.cpp` |
| Broj nenula u kolonama L | J. Gilbert, E. Ng, B. Peyton: *An Efficient Algorithm to Compute Row and Column Counts for Sparse Cholesky Factorization*, SIAM J. Matrix Anal. Appl. 15(4), 1994 | isto |
| Multifrontalna faktorizacija | I. Duff, J. Reid: *The Multifrontal Solution of Indefinite Sparse Symmetric Linear Equations*, ACM TOMS 9(3), 1983. [doi](https://doi.org/10.1145/356044.356047) | `src/cholesky/multifrontal.hpp` |
| Množenje gustih blokova | K. Goto, R. van de Geijn: *Anatomy of High-Performance Matrix Multiplication*, ACM TOMS 34(3), 2008. [doi](https://doi.org/10.1145/1356052.1356053) | `src/cholesky/dense_kernels.hpp` |
| Kad se isplate gusti blokovi | Y. Chen, T. Davis, W. Hager, S. Rajamanickam: *Algorithm 887: CHOLMOD*, ACM TOMS 35(3), 2008. [doi](https://doi.org/10.1145/1391989.1391995) | `src/cholesky/cholesky.cpp` |
| Faktorizacija red po red | T. Davis: *Direct Methods for Sparse Linear Systems*, SIAM, 2006 | `src/cholesky/simple_factor.hpp` |
| Format SELL-C-σ | M. Kreutzer, G. Hager, G. Wellein, H. Fehske, A. Bishop, 2014. [arXiv:1307.6209](https://arxiv.org/abs/1307.6209) | `include/ssolve/sell.hpp` |
| Kraći indeksi kolona | J. Saak, J. Schulze: *Diagonally-Addressed Matrix Nicknack*, 2023. [arXiv:2307.06305](https://arxiv.org/abs/2307.06305) | `include/ssolve/masked_row.hpp` |

## Šta smo još čitali

Za CG i množenje rijetke matrice i vektora, prije nego što smo izabrali formate i način paralelizacije.

**Množenje matrice i vektora**

- D. Galanopoulos i dr.: *DIV: An Index & Value compression method for SpMV on large matrices*, 2025. [doi](https://doi.org/10.1145/3721145.3725767)
- O. Asudeh i dr.: *Is Sparse Matrix Reordering Effective for Sparse Matrix-Vector Multiplication?*, 2025. [arXiv:2506.10356](https://arxiv.org/abs/2506.10356)
- L. Lombardo, F. Durastante: *Evaluating Rust for Sparse Matrix Kernels in Scientific Computing*, 2026. [arXiv:2606.19213](https://arxiv.org/abs/2606.19213)
- K. Bergmans, K. Meerbergen, R. Vandebril: *Algorithms for Parallel Shared-Memory Sparse Matrix-Vector Multiplication on Unstructured Matrices*, 2025. [arXiv:2502.19284](https://arxiv.org/abs/2502.19284)
- C. Alappat i dr.: *Performance Modeling of Streaming Kernels and Sparse Matrix-Vector Multiplication on A64FX*, 2020. [arXiv:2009.13903](https://arxiv.org/abs/2009.13903)
- P. Mpakos i dr.: *Feature-based SpMV Performance Analysis on Contemporary Devices*, 2023
- J. Gao i dr.: *A Systematic Literature Survey of Sparse Matrix-Vector Multiplication*, 2024. [arXiv:2404.06047](https://arxiv.org/abs/2404.06047)
- W. Liu, B. Vinter: *CSR5: An Efficient Storage Format for Cross-Platform Sparse Matrix-Vector Multiplication*, 2015. [arXiv:1503.05032](https://arxiv.org/abs/1503.05032)
- B. Bramas, P. Kus: *Computing the sparse matrix vector product using block-based kernels without zero padding*, 2018. [arXiv:1801.01134](https://arxiv.org/abs/1801.01134)
- E. Regnault, B. Bramas: *SPC5: an efficient SpMV framework vectorized using ARM SVE and x86 AVX-512*, 2023. [arXiv:2307.14774](https://arxiv.org/abs/2307.14774)
- C. Alappat i dr.: *A Recursive Algebraic Coloring Technique for Hardware-Efficient Symmetric Sparse Matrix-Vector Multiplication*, 2019. [arXiv:1907.06487](https://arxiv.org/abs/1907.06487)
- J. Zhang: *Verification Challenges in Sparse Matrix Vector Multiplication in High Performance Computing: Part I*, 2025. [doi](https://doi.org/10.4204/EPTCS.432.11)
- K. Suzuki, T. Iwashita: *PackSELL: A Sparse Matrix Format for Precision-Agnostic High-Performance SpMV*, 2026. [arXiv:2604.13433](https://arxiv.org/abs/2604.13433)
- A. Pirova i dr.: *Rethinking Sparse Formats for RISC-V: a Hierarchical Approach to High-Performance SpMV*, 2026. [arXiv:2609.11352](https://arxiv.org/abs/2609.11352)

**Trouglasti sistemi i paralelni prekondicioneri**

- T. Böhnlein i dr.: *Efficient Parallel Scheduling for Sparse Triangular Solvers*, 2025. [arXiv:2503.05408](https://arxiv.org/abs/2503.05408)
- R. Steiner i dr.: *Elasticity in Parallel Sparse Triangular Solve*, 2026. [arXiv:2607.02324](https://arxiv.org/abs/2607.02324)
- T. Suzuki: *Comparison of Algebraic Block Multi-Coloring and Leiden Methods for Parallel Preconditioning in the ICCG Method*, 2026. [arXiv:2609.00561](https://arxiv.org/abs/2609.00561)

**Konjugovani gradijenti**

- C. Alappat i dr.: *Algebraic Temporal Blocking for Sparse Iterative Solvers on Multi-Core CPUs*, 2023. [arXiv:2309.02228](https://arxiv.org/abs/2309.02228)
- A. Scolari, A.-J. Yzelman: *Effective implementation of the High Performance Conjugate Gradient benchmark on GraphBLAS*, 2023. [arXiv:2304.08232](https://arxiv.org/abs/2304.08232)
- A. Kashi i dr.: *Scaling the memory wall using mixed-precision: HPG-MxP on an exascale machine*, 2025. [arXiv:2507.11512](https://arxiv.org/abs/2507.11512)
- Y. Guo, E. de Sturler, T. Warburton: *An Adaptive Mixed-Precision and Dynamically Scaled Preconditioned Conjugate Gradient Algorithm*, 2025. [arXiv:2505.04155](https://arxiv.org/abs/2505.04155)
- J. Zhai i dr.: *EvoCG: Self-Evolving Precision Control for Faster Conjugate Gradient*, 2026. [arXiv:2611.04469](https://arxiv.org/abs/2611.04469)
- K. Rupp i dr.: *Pipelined Iterative Solvers with Kernel Fusion for Graphics Processing Units*, 2016. [arXiv:1410.4054](https://arxiv.org/abs/1410.4054)
