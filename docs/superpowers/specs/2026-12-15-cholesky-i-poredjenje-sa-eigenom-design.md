# Dizajn: direktni Cholesky solver i poređenje sa Eigenom

Datum: 15.12.2026. Stanje: **čeka odobrenje tima**. Dok nije odobren, ne piše se kod i ništa se ne briše.

Ovo je radni dokument. Prije predaje profesoru briše se iz repozitorija, a ono što vrijedi prelazi u README i izvještaj.

## 1. Zašto ovo radimo

Profesor je tražio tri stvari:

1. Benchmark četiri varijante: Eigen sekvencijalno, Eigen paralelno, naše sekvencijalno, naše paralelno. Cilj je da budemo blizu Eigena. Rezultati se sređuju i porede kao u zadnja dva izvještaja.
2. Dodatne matrice sa njegovog Drivea, a poslije će poslati još.
3. Uredan repozitorij sa README-om iz kojeg sam može ponoviti mjerenja.

Trenutno to ne možemo ispuniti iz dva razloga:

- **Njegove matrice ne možemo ni učitati.** `pegase_2`, `pegase_6` i `pegase_8` su kompleksne Hermitske, a naš čitač odbija kompleksne fajlove i cijeli kod radi samo sa `double`. Ni podrška za kompleksne brojeve ne bi bila dovoljna. CG sa Jacobijem je u probi u pregledniku na `pegase_8` nakon 5.205 iteracija dao rješenje sa greškom od 25%.
- **Poredili smo se samo sa Eigenovim CG-om.** Za ovakve matrice Eigen ima direktne solvere, `SimplicialLLT` i `PardisoLLT`. Zato profesor s pravom sumnja u rezultat "brži smo od Eigena". Verzija Eigena (5.0.1) je dobra, a pogrešan je bio izbor solvera.

Direktni Cholesky rješava oba problema. U probi je `pegase_8` riješen sa relativnim rezidualom 2,7·10⁻¹⁶.

## 2. Ciljevi

| # | Cilj | Kako znamo da je ispunjen |
|---|---|---|
| C1 | Sve tri `pegase` matrice se rješavaju tačno | relativni rezidual ≤ 10⁻¹⁰ na svakoj |
| C2 | Naš sekvencijalni je blizu Eigenovog | ukupno vrijeme ≤ 1,5 × `SimplicialLLT` na `pegase`, ≤ 1 × na matricama sa velikim popunjavanjem |
| C3 | Naš paralelni stvarno ubrzava | ≥ 2 × na 4 fizička jezgra na matricama sa velikim popunjavanjem |
| C4 | Poređenje je pošteno i potpuno | sve četiri varijante na istim matricama, sa istim ulazom i istim tipom brojeva |
| C5 | Profesor ponavlja mjerenje jednom komandom | radi na čistom Ubuntu 24.04 i u Colabu |
| C6 | Nova matrica ne traži izmjenu koda | fajl se stavi u `data/` i pojavi se u mjerenju i u UI-u |

C2 i C3 su ciljevi, ne obećanja. Ako ih ne dostignemo, izvještaj kaže koliko smo dobili i zašto.

Na malim `pegase` matricama ne očekujemo veliko paralelno ubrzanje, jer cijela faktorizacija traje djelić sekunde. `PardisoLLT` će vjerovatno ostati brži od našeg paralelnog, a izvještaj to prikazuje otvoreno.

**Nije cilj sada:** GPU, MPI, LU za nesimetrične ili indefinitne matrice, vlastito ugniježđeno dijeljenje (nested dissection), BiCGSTAB, Windows bez WSL-a.

**Šta bi bio neuspjeh i kad tehnički radi:**

- kod prepisan iz Eigena, CSparsea ili repozitorija drugog tima
- poređenje u kojem biramo slabijeg Eigena ili izostavimo matricu na kojoj gubimo
- brojevi u izvještaju koji se ne mogu naći u sačuvanom CSV-u
- README koji traži da profesor pogađa putanje

## 3. Ograničenja

- C++17, GCC ili Clang, CMake, OpenMP. Solver nema vanjskih biblioteka. Eigen i MKL koristi samo benchmark.
- Eigen ostaje na istom commitu (`bc3b398`).
- Postojeći testovi i postojeći CG moraju i dalje raditi.
- Laptop se ne koristi za mjerenja. Najmanja ciljna mašina ima 4 vCPU i 16 GB RAM-a. Matrica koja ne stane preskače se uz jasnu poruku.
- Rezultat je bit po bit isti za bilo koji broj niti. To svojstvo već ima naš CG i zadržavamo ga.

## 4. Razmotreni pristupi

| Pristup | Za | Protiv |
|---|---|---|
| A. Dodati samo kompleksne brojeve u CG | najmanje posla | na `pegase_2` i `pegase_8` ne daje upotrebljivo rješenje |
| **B. Direktni Cholesky, CG ostaje druga metoda** | tačan na svim `pegase`, ista klasa metode kao Eigenovi solveri | najviše posla: uređivanje, simbolička i numerička faza |
| C. Kompleksni sistem zapisati kao realni 2n × 2n | čitač i CG ostaju realni | ista loša uslovljenost kao A, četiri puta više elemenata |

**Izabran je B** (odobreno 15.12.2026).

## 5. Solver

### 5.1 Tok

```
fajl → čitač → donji trougao (CSC) → uređivanje → simbolička faza → numerička faza → rješavanje → provjera
                                     └──────── analyze ────────┘   └ factorize ┘   └─ solve ─┘
```

Tri koraka su odvojena u API-ju. Elektroenergetske mreže često rješavaju više sistema iste strukture, pa se `analyze` tada radi jednom.

```cpp
template <class Scalar>            // double ili std::complex<double>
class Cholesky {
 public:
  void analyze(const LowerCsc<Scalar>& a, const CholeskyOptions& options = {});
  void factorize(const LowerCsc<Scalar>& a);              // baca NotPositiveDefinite sa brojem kolone
  void solve(const Scalar* b, Scalar* x) const;
  const CholeskyStats& stats() const;                     // nnz(L), flops, supernodovi, memorija, vremena
};
```

`LowerCsc<Scalar>` je novi tip: donji trougao po kolonama, sortirani indeksi, `int64` pokazivači. Postojeći `CsrMatrix` ostaje kakav jeste, pa se stari kod ne dira. Realna matrica se pretvara iz `CsrMatrix`.

### 5.2 Učitavanje

Format se prepoznaje po sadržaju, ne po nastavku fajla:

- `%%MatrixMarket`: postojeći čitač, proširen na `complex` sa `hermitian`, `symmetric` i `general`
- bez zaglavlja, četiri kolone `red kolona re im`, indeksi od 1: format `pegase` fajlova; `n` je najveći indeks

Prije rješavanja se provjerava:

| Provjera | Poruka kad ne prođe |
|---|---|
| matrica je kvadratna | dimenzije |
| `A(i,j) = conj(A(j,i))`, sa tolerancijom 10⁻¹² prema najvećem elementu | prvi par koji odstupa |
| dijagonala postoji, realna je i pozitivna | broj reda |
| svaki pivot je pozitivan (tokom faktorizacije) | "matrica nije pozitivno definitna, stupac k" |

Kompleksna simetrična matrica koja nije Hermitska se odbija, jer Cholesky za nju ne vrijedi.

Ako su svi imaginarni dijelovi tačno nula, kao kod `pegase_6`, matrica se rješava kao realna, i kod nas i kod Eigena. Opcija `--scalar complex` to isključuje za oba.

### 5.3 Uređivanje

Vlastita implementacija algoritma Approximate Minimum Degree po radu Amestoy, Davis i Duff (1996): kvocijentni graf, približni vanjski stepen, apsorpcija elemenata, spajanje jednakih čvorova i odvajanje gustih redova. Piše se iz rada, ne iz tuđeg koda.

U tekstu i izvještaju pišemo "AMD uređivanje", da se ne miješa sa procesorom AMD EPYC.

### 5.4 Simbolička faza

Eliminaciono stablo (Liu), postorder, broj elemenata po koloni faktora (Gilbert, Ng, Peyton), zatim supernodovi: susjedne kolone iste strukture, uz spajanje malih. Ova faza unaprijed zna tačnu memoriju i broj operacija, pa solver može reći "treba 12 GB" prije nego počne.

### 5.5 Numerička faza, dva načina

1. **Jednostavni (up-looking), red po red.** Kratak je i lako se provjerava. Služi kao referenca u testovima i kao brži način za matrice sa malim popunjavanjem, kao što su `pegase`.
2. **Multifrontalni, po supernodovima.** Svaki supernod skupi doprinose djece u malu gustu matricu, uradi gusti Cholesky i preda ostatak roditelju. Rad se svodi na guste blokove, što koristi keš i vektorske instrukcije. Namijenjen je matricama sa velikim popunjavanjem.

Izbor je automatski, po omjeru operacija i nnz(L). Početni prag je 40, kao u biblioteci CHOLMOD, a konačni određujemo mjerenjem. Opcija `--factor simple|multifrontal` ga zadaje ručno.

Guste operacije pišemo sami: blokirani `potrf`, `trsm` i `syrk/gemm` sa pakovanjem i petljama fiksne veličine koje kompajler vektorizuje. Kompleksna verzija drži realni i imaginarni dio odvojeno unutar bloka.

### 5.6 Paralelizacija (OpenMP taskovi)

- **Po stablu.** Podstabla su nezavisna. Task roditelja kreće kad završi zadnje dijete (atomski brojač). Mala podstabla se grupišu u jedan task.
- **Unutar velikih frontova.** Pri vrhu stabla ostaje nekoliko velikih gustih blokova. Njih dijelimo na pločice, jer bi inače zadnji front ograničio ubrzanje.
- **Rješavanje.** Unaprijed po stablu od listova, unazad od korijena.

Nema zaključavanja: svako dijete piše samo svoj blok, a roditelj ih sabira u stalnom redoslijedu. Veličina pločice ne zavisi od broja niti. Zato je rezultat isti za 1 i za 16 niti.

Uređivanje i simbolička faza ostaju sekvencijalni. Izvještaj prikazuje njihov udio, jer po Amdahlovom zakonu ograničavaju ukupno ubrzanje.

### 5.7 CG kao druga metoda

Postojeći realni CG ostaje bez izmjena. Dodaje se kratka kompleksna verzija sa Jacobijem. Njena uloga je da u izvještaju pokaže zašto je za `pegase` potrebna direktna metoda.

### 5.8 Provjera tačnosti

Desna strana je `b = A·x*` za poznati slučajni `x*`. Svako pokretanje bilježi relativni rezidual `‖b − Ax‖/‖b‖` i grešku rješenja `‖x − x*‖/‖x*‖`. Provjera je odvojena od solvera i ne dijeli kod sa njim, kao i sada u `verify.cpp`.

## 6. Poređenje sa Eigenom

### 6.1 Šta se poredi

| Uloga | Solver | Niti |
|---|---|---|
| Eigen sekvencijalno | `SimplicialLLT` | 1 |
| Eigen sekvencijalno, jači | `PardisoLLT` (Intel MKL) | 1 |
| Eigen paralelno | `PardisoLLT` (Intel MKL) | 1, 2, 4, … |
| Naše sekvencijalno | Cholesky | 1 |
| Naše paralelno | Cholesky | 1, 2, 4, … |
| Dodatno | Eigen CG i naš najbolji CG | 1 i najviše |

CG radi do tolerancije 10⁻¹⁰, najviše 2n iteracija. Ako ne stigne, red ostaje u tabeli sa statusom `not_converged`.

`PardisoLLT` je Eigenov interfejs za Intelovu biblioteku. Navodimo to u izvještaju, jer se tu zapravo mjeri MKL. `SimplicialLLT` nema paralelnu verziju.

MKL je opcionalan. Bez njega se sve gradi i mjeri, a u tabeli umjesto tog reda piše kako se instalira. Na AMD procesorima MKL može raditi sporije nego na Intelu, pa uz svaki rezultat stoji procesor.

### 6.2 Pravila mjerenja

- Isti ulaz, ista desna strana, isti tip brojeva i iste zastavice kompajlera za sve.
- Mjere se odvojeno analiza, faktorizacija i rješavanje. Pretvaranje formata ulazi u analizu kod svih. Glavni broj je zbir.
- Najmanje 7 ponavljanja nakon jednog zagrijavanja. Prikazuju se medijan, minimum i maksimum. Ako jedno ponavljanje traje preko 60 s, rade se 3 i to je označeno.
- Svaki par (solver, broj niti) radi u svom procesu. Pad jednog ne ruši ostale, što je važno jer je `SimplicialLLT` na `audikw_1` pao.
- Ponavljanja se dijele u dva prolaza, drugi obrnutim redoslijedom. Ako se prolazi razlikuju više od 10%, red dobija oznaku "nestabilno".
- Niti su vezane za jezgra. Broj fizičkih i logičkih jezgara se prepoznaje sam.
- Preskočena matrica ostaje u tabeli sa razlogom.
- Ne mjeri se na bateriji, kao i do sada.

### 6.3 Matrice

| Grupa | Matrice |
|---|---|
| Profesorove | `pegase_2`, `pegase_6`, `pegase_8` i sve što stavi u `data/` |
| Male i srednje | `hood`, `ecology2`, `tmt_sym`, `thermal2` |
| Velike | `apache2`, `G3_circuit`, `ldoor`, `inline_1` |
| Samo uz dovoljno memorije | `Emilia_923`, `audikw_1` |

### 6.4 Format rezultata

Jedan fajl `results/<mašina>/poredjenje.csv`, jedan red po ponavljanju. UI, tabele i izvještaj čitaju samo njega, pa mogu nastajati paralelno:

```
run_id, machine, cpu, physical_cores, logical_cpus, ram_gb, compiler, flags, git_commit, eigen_version, mkl_version,
matrix, n, nnz, scalar, solver, threads, pass, repeat, status, reason,
analyze_s, factor_s, solve_s, total_s, nnz_l, flops, peak_mb, rel_residual, fwd_error
```

`solver` je jedno od: `eigen-simplicial`, `eigen-pardiso`, `ours-cholesky`, `eigen-cg`, `ours-cg`.
`status` je jedno od: `ok`, `not_positive_definite`, `not_converged`, `skipped`, `failed`.

## 7. Gdje se pokreće

Mjerenja i duga pokretanja ne idu na laptop. Na njemu se samo piše kod.

| Posao | Gdje | Zašto |
|---|---|---|
| Build, testovi, `pegase` i manje matrice | GitHub Actions | repozitorij je javan, pa je besplatno i bez ograničenja minuta; 4 vCPU, 16 GB, najviše 6 h po poslu; zapis pokretanja je javan i vidi ga i profesor |
| Ručni rad kad zatreba (debug, probe) | GitHub Codespaces, 4 jezgra i 16 GB | nalog nudi samo 2 ili 4 jezgra (provjereno 15.12.2026); 120 jezgro-sati mjesečno je oko 30 h na 4 jezgra |
| Skaliranje, prvi izbor | Lightning AI Studio | do 32 CPU-a na besplatnom planu, bez kartice, traži broj telefona; veće mašine troše kredit, 0,51 do 2,22 USD po satu |
| Skaliranje, ako je još dostupna | mašina sa zadnjih AMD mjerenja (EPYC, 9 vCPU) | nastavlja se na prošli izvještaj; zna Lolić |
| Profesorovo ponavljanje | Colab notebook ili njegov Linux | 2 vCPU u besplatnoj verziji, dovoljno za provjeru |

- Skaliranje se ne zaključuje sa 2 ni 4 vCPU-a, jer su to obično jedno ili dva fizička jezgra. Rezultati sa Actions mašine služe za poređenje četiri varijante, a krive ubrzanja dolaze sa veće mašine.
- Actions ne garantuje isti procesor svaki put. Zato se sve četiri varijante za jednu matricu mjere u istom poslu, a procesor se upisuje u CSV.
- Svaka tabela u izvještaju koristi samo rezultate sa iste mašine.
- Da se ne troši kredit, na većoj mašini se prvo sve provjeri na `pegase`, pa tek onda pokreću velike matrice.
- Isti `run.sh` radi na svim mašinama, pa promjena mašine ne mijenja kod.

Otpali su: Oracle Always Free (2 ARM jezgra, a MKL ne radi na ARM-u), Azure for Students (prijavljeno ograničenje oko 4 vCPU-a), Google Cloud proba (traži karticu) i Colab Pro (plaća se).

## 8. Repozitorij

Sada ima 702 fajla i oko 90 MB. Od toga je 498 fajlova u `results/`, a 403 su sirovi VTune izvozi.

**Briše se iz trenutne verzije** (sve ostaje u git historiji pod oznakom `prije-ciscenja`):

- sirovi VTune izvozi u `results/` i slike ekrana u `docs/results/vtune-i5-1335U-linux/`; ostaje sažetak u `docs/results/vtune-i5-1335U-linux.md`, bez linkova na obrisane slike
- 20 fajlova sa snimljenim rješenjima i mjerenjima pojedinačnih kernela (`solutions*/`, `*kernels*.csv`), 19 MB; stari UI ih koristi samo za slike razlika
- `docs/papers/`, 25 PDF-ova i 38 MB; zamjenjuje ih `docs/literatura.md` sa linkovima
- zastarjeli `docs/solver-flow.md` i `docs/openmp-plan.md`; tačni dijelovi prelaze u novi `docs/kako-radi.md`, a komentari u kodu koji upućuju na njih se ispravljaju
- skripte koje poslije spajanja niko ne poziva

**Ostaje:** oba izvještaja, prezentacija, ostali stari CSV rezultati i `apps/methods`, jer je profesor tražio posebne izvršne fajlove za VTune. Cholesky dobija svoj, `cholesky_seq` i `cholesky_omp`.

Cilj je ispod 280 fajlova i 20 MB. Historija se ne prepisuje, pa `.git` ostaje oko 60 MB. To je namjerno: linkovi u oba predana izvještaja vode na tačno određene commitove i moraju nastaviti raditi.

**Jedna skripta**, `run.sh`:

| Komanda | Radi |
|---|---|
| `./run.sh setup` | Eigen submodul, matrice, opcionalno MKL u lokalno okruženje bez `sudo` |
| `./run.sh test` | debug build i svi testovi |
| `./run.sh bench --quick` | samo `pegase`, za brzu provjeru |
| `./run.sh bench` | sve matrice koje stanu u memoriju |
| `./run.sh ui` | otvara prikaz rezultata |
| `./run.sh all` | sve redom, sa `--quick` |

Matrice se ne stavljaju u repozitorij. `setup` ih preuzima sa profesorovog Drivea i iz SuiteSparsea i provjerava SHA-256.

**README** je na bosanskom i kratak: šta projekat radi, tabela glavnih rezultata, tačne komande, kako dodati svoju matricu, kako čitati rezultat, struktura foldera, tim. Uz njega ide Colab notebook sa istim komandama.

## 9. UI

Postojeći server ostaje (Python bez dodatnih paketa). Mijenja se sadržaj, a jezik postaje bosanski. Prikaz radi odmah iz sačuvanih rezultata, bez builda, i na Windowsu.

```
┌ Pregled ─ Matrice ─ Skaliranje ─ Tačnost ─ Pokreni ─ Ranije (CG) ────────────┐
│ Mašina [ i5-1335U ▾ ]                                  Niti [ najviše ▾ ]    │
│                                                                              │
│ pegase_8   18.482 reda   kompleksna                                          │
│   Eigen sekvencijalno   ██████████████   __ ms                               │
│   Eigen paralelno       ██████           __ ms                               │
│   naše sekvencijalno    ████████████████ __ ms   __ × Eigen sekv.            │
│   naše paralelno        ███████          __ ms   __ × Eigen par.             │
│   boje: analiza, faktorizacija, rješavanje              rezidual: __         │
└──────────────────────────────────────────────────────────────────────────────┘
```

- **Pregled:** sve matrice, četiri varijante, faze po bojama, omjer prema Eigenu. Vidi se i gdje gubimo.
- **Matrice:** slika strukture, dimenzije, tip, nnz, popunjavanje faktora. Slike su unaprijed napravljene i sačuvane.
- **Skaliranje:** ubrzanje po broju niti, naše i Pardiso, uz idealnu liniju.
- **Tačnost:** rezidual i greška rješenja za svaki solver.
- **Pokreni:** izbor matrice ili svog fajla, broj niti, uživo ispis, rezultat se odmah dodaje u prikaz.
- **Ranije (CG):** tabele iz prošlih faza, uključujući OpenMP i AMD EPYC mjerenja kojih sada nema u prikazu. Slike razlika rješenja se ukidaju.

## 10. Izvještaj

PDF na bosanskom u stilu zadnja dva: kratke sekcije, tabele, grafovi i linkovi na kod. Sadržaj:

1. Šta je traženo i šta je urađeno
2. Matrice, sa objašnjenjem zašto CG ne uspijeva na `pegase`
3. Kako radi naš Cholesky
4. Uslovi mjerenja i mašina
5. Četiri varijante na svim matricama
6. Skaliranje po broju niti i po veličini matrice
7. Gdje gubimo od Eigena i zašto
8. Ispravka ranijeg zaključka "brži smo od Eigena": vrijedio je samo za CG
9. Šta slijedi (GPU)

Svaki broj dolazi iz CSV-a u repozitoriju, a uz tabelu stoji komanda koja ga ponavlja.

## 11. Testiranje

- **Uređivanje:** rezultat je ispravna permutacija; popunjavanje na svim matricama najviše 10% veće od Eigenovog AMD-a; rubni slučajevi: prazna, dijagonalna, gusta matrica i matrica sa nepovezanim dijelovima.
- **Simbolička faza:** predviđeni nnz(L) jednak stvarnom.
- **Numerička faza:** oba načina se porede međusobno, sa gustim Choleskyjem na malim slučajnim matricama i sa Eigenom; realni i kompleksni slučaj.
- **Paralelno:** rezultat identičan za 1, 2, 4 i 8 niti; posebna provjera trke podataka (ThreadSanitizer ili ponovljena pokretanja ako lažno prijavljuje OpenMP).
- **Greške:** indefinitna, nehermitska, singularna, nepotpun fajl, pogrešan indeks, premalo memorije.
- **Cijeli tok:** `./run.sh all` na čistom Ubuntu 24.04 i u Colabu.

## 12. Redoslijed

| Faza | Rezultat | Zavisi od |
|---|---|---|
| 0. Polazna mjerenja Eigena | `SimplicialLLT` i `PardisoLLT` na `pegase` i SuiteSparse matricama, da znamo cilj | – |
| 1. Čitač i tipovi | `pegase` se učitava i provjerava | – |
| 2. Sekvencijalni Cholesky | uređivanje, simbolička faza, oba numerička načina, rješavanje | 1 |
| 3. Paralelni Cholesky | taskovi po stablu, pločice, paralelno rješavanje | 2 |
| 4. Kompleksni CG | kratka verzija sa Jacobijem | 1 |
| 5. Benchmark | CSV iz 6.4 i `run.sh bench` | 2 |
| 6. Čišćenje i README | sekcija 8 | 5 |
| 7. UI | sekcija 9 | format iz 6.4 |
| 8. Izvještaj | završna mjerenja i PDF | 3, 5 |

Pošto je format rezultata unaprijed određen, faze 4, 5, 6 i 7 mogu raditi različiti članovi tima.

Ako ponestane vremena, otpadaju ovim redom: kompleksni CG, paralelno rješavanje (faktorizacija ostaje paralelna), pa pločice unutar velikih frontova. Bez pločica cilj C3 vjerovatno nije dostižan i izvještaj to mora reći. Ostalo je obavezno, jer ga je profesor izričito tražio.

## 13. Rizici

| Rizik | Šta radimo |
|---|---|
| Nove profesorove matrice nisu pozitivno definitne | Solver to jasno prijavi. Tada treba LDLᴴ ili LU, što je posebna odluka. |
| MKL se ne instalira bez `sudo` ili se sukobi sa GCC OpenMP-om | Provjerava se u fazi 0. Rezerva je GitHub Actions ili Colab, gdje imamo `root`. |
| Paralelno ubrzanje na `pegase` je malo | Očekivano. Pokazujemo skaliranje na velikim matricama i objašnjavamo razliku. |
| AMD uređivanje sporo na milion redova | Mjeri se od početka, uz Eigenov AMD kao poređenje. |
| `pegase_2` nije pozitivno definitna | Još nije potvrđeno faktorizacijom. Faza 0 to provjerava prva. |
| "Eigen paralelna" profesoru znači nešto drugo | Mjerimo i `PardisoLLT` i Eigenov CG sa OpenMP-om, pa su oba tumačenja pokrivena. |

## 14. Šta je prepušteno onome ko implementira

Imena internih fajlova i funkcija, veličina bloka i pločice, prag za spajanje supernodova, prag između dva numerička načina (određuje se mjerenjem), raspored elemenata u UI-u unutar opisanih tabova i alat za izradu PDF-a, dok izgled prati prethodne izvještaje.

## 15. Odluke koje je predložio Claude, a tim ih treba potvrditi

1. Dva numerička načina umjesto jednog, zato što su `pegase` i velike matrice različiti slučajevi.
2. Realno rješavanje kad je imaginarni dio nula (`pegase_6`).
3. `PardisoLLT` kao "Eigen paralelno", uz opcionalni MKL.
4. README, UI i izvještaj na bosanskom, a kod i komentari na engleskom.
5. Brisanje navedeno u sekciji 8, uz oznaku `prije-ciscenja`.
6. MPI, BiCGSTAB i pipelined CG iz prezentacije ostaju van ove faze i to piše u izvještaju.

## Literatura

- P. Amestoy, T. Davis, I. Duff: An Approximate Minimum Degree Ordering Algorithm, SIAM J. Matrix Anal. Appl. 17(4), 1996.
- J. Liu: The Role of Elimination Trees in Sparse Factorization, SIAM J. Matrix Anal. Appl. 11(1), 1990.
- J. Gilbert, E. Ng, B. Peyton: An Efficient Algorithm to Compute Row and Column Counts for Sparse Cholesky Factorization, SIAM J. Matrix Anal. Appl. 15(4), 1994.
- I. Duff, J. Reid: The Multifrontal Solution of Indefinite Sparse Symmetric Linear Equations, ACM TOMS 9(3), 1983.
- Y. Chen, T. Davis, W. Hager, S. Rajamanickam: Algorithm 887: CHOLMOD, ACM TOMS 35(3), 2008.
