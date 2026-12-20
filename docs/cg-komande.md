# CG solver: komande i mjerenja

Ovdje su komande za pojedinačne CG metode: formate, prekondicionere i VTune profile. Poređenje sa Eigenovim CG-om na 1–8 niti (`./run.sh cg`) i rezultati su u [README-u](../README.md#cg-rezultati). Kako CG radi: [kako-radi.md](kako-radi.md#iterativni-solver-cg).

## Build

Alate i Eigen priprema `./run.sh setup`. CG program i mjerenja se prave ovako:

```bash
cmake --preset release
cmake --build build/release
```

Samo solver, bez Eigena i mjerenja: `cmake --build build/release --target solve`. Na WSL2 je `/mnt/c` spor, pa build i matrice držite na Linux disku: dodajte `-B ~/p08/build/release` prvoj komandi i tu putanju koristite dalje.

## Rješavanje jedne matrice

```bash
build/release/solve --matrix poisson3d:100 --precond jacobi
build/release/solve --matrix data/thermal2.mtx --precond ic0 --order rcm --threads 4 --blocks 4
build/release/solve --matrix data/ldoor.mtx --tol 1e-8 --maxit 5000 --out x.txt
build/release/solve --matrix A.mtx --rhs b.txt --out x.txt
```

Matrica mora biti realna, simetrična i pozitivno definitna.

| Opcija | Značenje |
| --- | --- |
| `--precond` | `none`, `jacobi`, `sgs`, `ic` (nepotpuni Cholesky kao u Eigenu), `ic-fixed` (isti, bez dvije Eigenove greške), `ic0` (bez popunjavanja) |
| `--rhs FAJL` | desna strana, n brojeva. Bez nje je b = A·1. `--problem random` daje istu desnu stranu kao mjerenja |
| `--format sell` | SELL-C-σ umjesto CSR-a, uz `--chunk 4/8/16/32` i `--sigma N` |
| `--order rcm` | prvo prenumeriše redove tako da nenule budu uz dijagonalu. Rješenje je u redoslijedu iz fajla |
| `--threads N` | OpenMP sa N niti |
| `--blocks B` | prekondicioner po blokovima (blok-Jacobi), B blokova |
| `--history FAJL` | ‖r‖ / ‖b‖ po iteracijama |

Izlazni kod je 0 ako je rješenje nađeno i provjereno, 2 ako nije konvergiralo, a 1 za neispravan ulaz.

## Niti

Svaku nit vežite za jedan logički procesor. `thread_sweep.py placements` ispisuje brze i spore jezgre računara i rasporede niti napravljene od njih.

```bash
python3 scripts/thread_sweep.py placements
OMP_PLACES="{0},{2}" OMP_PROC_BIND=close build/release/methods/cg_jacobi --matrix data/thermal2.mtx --threads 2
python3 scripts/thread_sweep.py stream --build build/release --out results/moja-masina/stream.csv
python3 scripts/thread_sweep.py methods --build build/release --matrix data/thermal2.mtx \
    --methods cg_jacobi,cg_ic0_rcm_bj --maxit 300 --repeat 3 --out results/moja-masina/scaling-thermal2.csv
build/release/roofline --matrix data/thermal2.mtx --threads 4
```

`roofline` pokazuje koliko je svaki dio iteracije blizu onome što memorija može dati. Rezultati: [OpenMP na i5-1335U](results/openmp-i5-1335U-linux.md).

## Poređenje sa Eigenovim CG-om

Priključite punjač i zatvorite druge programe. `run_bench.py` odbija rad na bateriji bez `--allow-battery`. Za svako mjerenje koristite novi CSV.

```bash
./run.sh setup --sve      # velike matrice u data/

# Brzina: 100 iteracija, oko 20 minuta. Dozvoljeno je najviše 1,05 Eigenovog vremena.
python3 scripts/run_bench.py --build build/release --data-dir data --mode fixed --maxit 100 --repeat 11 \
    --solvers eigen-E0,ours,eigen-E1,ours-jacobi --out results/moja-masina/g1-real.csv
python3 scripts/summarize.py results/moja-masina/g1-real.csv --metric iteration \
    --gate eigen-E0=ours --gate eigen-E1=ours-jacobi

# Tačnost: do konvergencije, oko sat vremena.
python3 scripts/run_bench.py --build build/release --data-dir data --maxit 30000 --repeat 3 --warmup 0 \
    --matrices ecology2,apache2,tmt_sym,G3_circuit,thermal2,hood \
    --solvers eigen-E1,ours-jacobi,ours-sell-jacobi,ours-sgs,eigen-E4,ours-ic,ours-ic-fixed,ours-ic0 \
    --compare same-precond --out results/moja-masina/g1-real-solve.csv
python3 scripts/summarize.py results/moja-masina/g1-real-solve.csv \
    --gate eigen-E1=ours-jacobi --gate eigen-E1=ours-sell-jacobi --gate eigen-E4=ours-ic

# Provjera pomoću SciPy-ja (pip install scipy) i izbor SELL parametara.
python3 scripts/check_against_scipy.py --build build/release --matrix data/apache2.mtx
python3 scripts/sweep_sell.py --build build/release --data-dir data --out results/moja-masina/sell-sweep.csv
```

Kako tok mjerenja izgleda: [benchmark-flow.md](benchmark-flow.md). Rezultati: [CG na i5-1335U](results/g1-i5-1335U-wsl2.md).

## Profilisanje

Preset `profile` daje iste opcije kao `release`, uz simbole za profiler. Svaka metoda je poseban program u `build/profile/methods`, pa profiler vidi samo nju.

```bash
cmake --preset profile
cmake --build build/profile --target methods
```

| Program | Metoda |
| --- | --- |
| `cg_jacobi`, `cg_sell_jacobi` | CG sa Jacobijem, CSR i SELL-8-256 |
| `cg_sgs`, `cg_sgs_bj` | simetrični Gauss-Seidel, i po blokovima |
| `cg_ic`, `cg_ic_fixed`, `cg_ic_fixed_bj` | nepotpuni Cholesky kao u Eigenu, ispravljen, i ispravljen po blokovima |
| `cg_ic0`, `cg_ic0_bj` | IC(0), i po blokovima |
| `cg_ic0_rcm`, `cg_ic0_rcm_bj` | IC(0) poslije RCM-a, i po blokovima |
| `eigen_e1`, `eigen_e1_omp` | Eigenov CG sa Jacobijem, sekvencijalno i sa OpenMP-om |
| `eigen_e4`, `eigen_e4_omp` | Eigenov CG sa nepotpunim Choleskyjem, sekvencijalno i sa OpenMP-om |

Bez `--threads` naše metode rade sekvencijalno. Sa `--threads N` verzije bez `_bj` paralelizuju sve osim trouglastih sistema, a `_bj` verzije i njih, po blokovima.

Za Intel VTune kernel prvo mora dozvoliti čitanje brojača, a Intelov drajver mora biti učitan:

```bash
source /opt/intel/oneapi/setvars.sh
sudo sysctl kernel.perf_event_paranoid=0 kernel.kptr_restrict=0 kernel.yama.ptrace_scope=0
sudo /opt/intel/oneapi/vtune/latest/sepdk/src/insmod-sep -g "$(id -gn)"
scripts/profile_method.sh cg_ic0 data/thermal2.mtx results/moja-masina/vtune    # jedna metoda
scripts/profile_vtune.sh data/thermal2.mtx results/moja-masina/vtune            # devet sekvencijalnih, redom
python3 scripts/vtune_table.py results/prije results/poslije                    # poređenje
```

VTune mjeri samo iteracije, bez čitanja matrice i pripreme prekondicionera. Šta su profili pokazali i šta je zbog njih ubrzano: [profiling-po-metodama.md](profiling-po-metodama.md) i [VTune na i5-1335U](results/vtune-i5-1335U-linux.md).
