# Cholesky solver i benchmark: plan implementacije

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Vlastiti sekvencijalni i paralelni sparse Cholesky za realne i kompleksne HPD matrice, izmjeren protiv Eigenovih `SimplicialLLT` i `PardisoLLT`.

**Architecture:** Novi modul `cholesky` radi nad donjim trouglom u CSC formatu i dijeli posao na `analyze`, `factorize` i `solve`. Postojeći CG se ne mijenja. Benchmark je poseban program koji mjeri jedan solver po procesu, a Python skripta pokreće kombinacije i piše jedan CSV.

**Tech Stack:** C++17, OpenMP, CMake, Eigen `bc3b398`, Intel MKL (opcionalno, samo benchmark), Python 3 bez dodatnih paketa.

**Spec:** [dizajn](../specs/2026-12-15-cholesky-i-poredjenje-sa-eigenom-design.md). Ovaj plan pokriva faze 0 do 5. Čišćenje, README, UI i izvještaj (faze 6 do 8) dobijaju svoj plan kad postoje stvarni rezultati.

**Izvršenje:** u ovoj sesiji, direktno na `main`, po zahtjevu korisnika. Commit poslije svakog zadatka.

## Global Constraints

- Solver nema vanjskih biblioteka. Eigen i MKL koristi samo benchmark.
- Kod i komentari na engleskom, README, UI i izvještaj na bosanskom.
- Rezultat faktorizacije je bit po bit isti za svaki broj niti.
- Piše se iz radova navedenih u dizajnu, ne iz koda Eigena, CSparsea, CHOLMOD-a ili drugog tima.
- Svi postojeći testovi i dalje prolaze.
- Prihvaćeno rješenje: relativni rezidual ≤ 1e-10.

## Review Focus

- Fajl sa samo jednim trouglom bez zaglavlja → poruka koji par fali, ne pogrešno rješenje. (Zadatak 1)
- Windows krajevi reda i prazne linije u `pegase` fajlu → normalno učitavanje. (Zadatak 1)
- Matrica sastavljena od više nepovezanih dijelova ili čisto dijagonalna → ispravno rješenje. (Zadaci 2, 3, 4)
- Matrica koja nije pozitivno definitna, i kad greška nastane u paralelnom tasku → izuzetak sa brojem kolone, bez rušenja. (Zadaci 3, 5)
- Faktor ne stane u memoriju → poruka sa potrebnom količinom prije alokacije. (Zadatak 6)

---

### Task 1: Donji trougao i učitavanje kompleksnih matrica

**Files:**
- Create: `include/ssolve/lower_csc.hpp`, `src/cholesky/lower_csc.cpp`, `include/ssolve/hpd_input.hpp`, `src/io/hpd_input.cpp`
- Test: `tests/test_hpd_input.cpp`
- Modify: `CMakeLists.txt`

**Interfaces (Produces):**
```cpp
using Complex = std::complex<double>;
template <class S> struct LowerCsc { Index n; AlignedArray<std::int64_t> col_ptr; AlignedArray<Index> row; AlignedArray<S> val; };
template <class S> struct Triplets { Index n; std::vector<Index> row, col; std::vector<S> val; };
template <class S> LowerCsc<S> lower_from_triplets(const Triplets<S>& full);   // both triangles in, throws if not Hermitian
LowerCsc<double> lower_from_csr(const CsrMatrix& a);                           // throws if not symmetric
enum class ScalarChoice { Auto, Complex };
struct HpdInput { bool is_complex; LowerCsc<double> real; LowerCsc<Complex> complex; std::int64_t nnz_full; };
HpdInput load_hpd_input(const std::string& spec, ScalarChoice choice = ScalarChoice::Auto);
HpdInput parse_complex_triplets(std::string_view text, const std::string& name, ScalarChoice choice);
template <class S> void multiply(const LowerCsc<S>& a, const S* x, S* y);       // y = A x, plain loops
template <class S> double relative_residual(const LowerCsc<S>& a, const S* b, const S* x);
```

- [ ] Testovi: 2×2 Hermitski primjer daje donji trougao `{2, 1-1i, 3}`; CRLF i prazne linije; imaginarni dijelovi nula → `is_complex == false`, uz `ScalarChoice::Complex` ostaje kompleksna; greške "not Hermitian" (fali drugi trougao, pogrešan znak imaginarnog dijela), "diagonal" (fali, nije realna, nije pozitivna), loš indeks sa brojem linije; MatrixMarket `complex hermitian` i `complex general`.
- [ ] Implementacija, `ctest -R test_hpd_input` prolazi, commit.

### Task 2: AMD uređivanje

**Files:** Create `include/ssolve/amd_order.hpp`, `src/cholesky/amd_order.cpp`; Test `tests/test_amd_order.cpp`

**Interfaces:**
```cpp
// order[k] = old index of the k-th pivot. Pattern is the lower triangle; values are not read.
std::vector<Index> amd_order(Index n, const std::int64_t* col_ptr, const Index* row);
```

- [ ] Testovi: permutacija za praznu, dijagonalnu, gustu, strelastu i nepovezanu matricu; strelasta matrica daje faktor bez popunjavanja; na `poisson2d:60` i `poisson3d:14` nnz(L) je najviše 10% veći nego kod Eigenovog `AMDOrdering` (test u `test_solvers`, gdje Eigen postoji).
- [ ] Implementacija po Amestoy, Davis, Duff (1996): kvocijentni graf, približni stepen, apsorpcija elemenata, nerazlučivi čvorovi po hešu, gusti redovi na kraj. Commit.

### Task 3: Simbolička faza

**Files:** Create `src/cholesky/symbolic.hpp`, `src/cholesky/symbolic.cpp`; Test `tests/test_cholesky_symbolic.cpp`

**Interfaces:**
```cpp
std::vector<Index> elimination_tree(Index n, const std::int64_t* col_ptr, const Index* row);  // upper pattern by column; -1 = root
std::vector<Index> postorder(const std::vector<Index>& parent);
std::vector<Index> column_counts(...);   // nnz of each column of L with the diagonal
struct Supernodes { std::vector<Index> start; std::vector<std::int64_t> row_ptr; std::vector<Index> rows; std::vector<Index> parent; };
```

- [ ] Testovi: stablo i brojevi se porede sa gustim simboličkim Choleskyjem na 200 slučajnih malih matrica; više korijena; supernodovi pokrivaju sve kolone tačno jednom.
- [ ] Implementacija, commit.

### Task 4: Sekvencijalna numerička faza i rješavanje

**Files:** Create `include/ssolve/cholesky.hpp`, `src/cholesky/cholesky.cpp`, `src/cholesky/dense_kernels.hpp`; Test `tests/test_cholesky.cpp`

**Interfaces:**
```cpp
enum class FactorKind { Auto, Simple, Multifrontal };
struct CholeskyOptions { FactorKind kind = FactorKind::Auto; bool parallel = false; };
struct CholeskyStats { std::int64_t nnz_l; double flops; Index supernodes; std::int64_t factor_bytes, peak_bytes; FactorKind used; double order_s, symbolic_s, factor_s; };
class NotPositiveDefinite : public std::runtime_error { public: Index column; };
template <class S> class Cholesky { void analyze(const LowerCsc<S>&, const CholeskyOptions& = {}); void factorize(const LowerCsc<S>&); void solve(const S* b, S* x) const; const CholeskyStats& stats() const; };
```

- [ ] Testovi za oba načina i oba tipa brojeva: slučajne HPD matrice protiv gustog Choleskyja, `poisson2d`, `poisson3d`, `point27` sa rezidualom ≤ 1e-13, dijagonalna, n = 1, nepovezana, ponovna faktorizacija sa novim vrijednostima, indefinitna baca `NotPositiveDefinite` sa tačnom kolonom originalne matrice, guste operacije za sve veličine 1 do 70 protiv naivne verzije.
- [ ] Implementacija, commit.

### Task 5: Paralelna numerička faza

**Files:** Modify `src/cholesky/cholesky.cpp`; Test `tests/test_cholesky_omp.cpp`

- [ ] Testovi: faktor i rješenje bit po bit isti za 1, 2, 3, 4, 8 niti i za sekvencijalni multifrontalni način; `NotPositiveDefinite` iz taska stiže do pozivaoca; 50 ponavljanja na maloj matrici sa mnogo podstabala.
- [ ] Taskovi po stablu sa atomskim brojačem djece, pločice u velikim frontovima, paralelno rješavanje. Commit.

### Task 6: Benchmark četiri varijante

**Files:**
- Create: `bench/direct_solvers.hpp`, `bench/eigen_direct.cpp`, `bench/eigen_pardiso.cpp`, `apps/bench_direct.cpp`, `scripts/compare.py`
- Modify: `CMakeLists.txt` (opcija `SSOLVE_MKL_DIR`, prazna po defaultu), `tests/test_scripts.py`

**Interfaces:** `bench_direct --matrix SPEC --solver eigen-simplicial|eigen-pardiso|ours-cholesky|eigen-cg|ours-cg --threads N --repeat R --scalar auto|complex` ispisuje CSV red po ponavljanju sa kolonama iz dizajna 6.4. `scripts/compare.py --build DIR --data-dir DIR --out CSV [--quick] [--threads 1,2,4]` pokreće sve i ispisuje tabelu.

- [ ] Testovi: `eigen-simplicial` i `ours-cholesky` se slažu na `poisson2d:30` do 1e-10; `compare.py` na maloj generisanoj matrici pravi CSV sa svim kolonama; premalo memorije daje `skipped` sa potrebnom količinom; build bez MKL-a radi i `eigen-pardiso` kaže kako se uključuje.
- [ ] Implementacija, prvo poređenje na tri `pegase` matrice, commit.
