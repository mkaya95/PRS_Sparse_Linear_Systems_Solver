#!/usr/bin/env bash
# Sve komande projekta na jednom mjestu. Radi na Linuxu i WSL2.
#
#   ./run.sh setup            alati, Eigen, Intel MKL, CHOLMOD i profesorove matrice (27 MB)
#   ./run.sh setup --sve      isto, i deset velikih matrica iz SuiteSparsea (nekoliko GB)
#   ./run.sh setup --bez-mkl  bez Intel MKL-a (1,1 GB) i CHOLMOD-a. Tada se poredi samo sa Eigenovim vlastitim
#                             solverima, koji rade na jednoj niti
#   ./run.sh test             build sa provjerama memorije i svi testovi
#   ./run.sh bench --quick    poređenje sa Eigenom na profesorovim matricama, oko 1 min
#   ./run.sh bench            poređenje na svim matricama iz foldera data/
#   ./run.sh mjerenje         cijelo mjerenje za izvještaj: sve matrice iz foldera data/ i dva grafa koja sam napravi.
#                             Traje satima. Može se prekinuti, a kad se ponovo pokrene nastavlja gdje je stalo
#   ./run.sh cg               CG: Eigenov sa Jacobi i sa IC prekondicionerom, naš sa istim Jacobijem, sa IC(0) i sa
#                             blok IC(0), na 1, 2, 4 i 8 niti, na matricama do 20 miliona nenula, i propusnost memorije
#                             (STREAM). Oko 3 sata, i isto nastavlja gdje je stalo
#   ./run.sh rast             CG i direktni solver na sve većim 3D mrežama (poisson3d, od 64 hiljade do 8 miliona
#                             nepoznatih), sa svim jezgrama: gdje CG postaje brži i gdje direktnom ponestane memorije.
#                             Oko pola sata na laptopu sa 8 jezgara, i isto nastavlja gdje je stalo
#   ./run.sh rast --sve       isto, i mreže od 3,4 i 15,6 miliona nepoznatih. Oko sat i po, a treba 48 GB memorije
#   ./run.sh provjera [IME [NITI]]   isto poređenje u jednom kratkom programu (apps/check_against_eigen.cpp), bez
#                             ostatka našeg koda za mjerenje. Bez imena ide kroz profesorove matrice
#   ./run.sh rezultati        ponovo ispisuje sačuvane tabele: direktni solveri, CG i rast
#   ./run.sh prikaz           slike matrica i snimak rada niti za stranicu (bench ih ne pravi)
#   ./run.sh ui               prikaz rezultata u browseru
#   ./run.sh grijanje         stan koji naš solver grije uživo, u browseru
#   ./run.sh ui --izvoz F     isti prikaz kao jedan HTML fajl F, radi i bez servera
#   ./run.sh all              setup, test i bench --quick
#
# Svoju matricu stavite u data/ (.mtx ili .txt), pa pokrenite ./run.sh bench --matrices IME.
# Ostale opcije poređenja: ./run.sh bench --help
#
# P08_BUILD i P08_DATA mijenjaju foldere za build i matrice, npr. na WSL2 gdje je /mnt/c spor.
# P08_EIGEN, P08_MKL i P08_CHOLMOD su folderi u kojima to već imate, ako ne želite preuzimati ponovo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

build="${P08_BUILD:-build}"
data="${P08_DATA:-data}"
mkl="${P08_MKL:-$build/mkl}"
cholmod="${P08_CHOLMOD:-$build/cholmod}"
tools="$build/tools"
export PATH="$PWD/$tools/bin:$PATH"

stop() {
  echo "$1" >&2
  exit 1
}

need_tools() {
  local missing=""
  for tool in cmake ninja g++ python3; do
    command -v "$tool" > /dev/null || missing+=" $tool"
  done
  [ -z "$missing" ] || stop "Nedostaje:$missing. Prvo pokrenite ./run.sh setup"
}

# CHOLMOD iz Ubuntu/Debian paketa, raspakovan u folder projekta, pa sudo nije potreban. Kao BLAS dobija MKL,
# isti koji koristi i PARDISO.
get_cholmod() {
  local from="$cholmod/paketi" library
  if ! command -v apt-get > /dev/null || ! command -v dpkg > /dev/null; then
    echo "Nema apt-a, pa se CHOLMOD preskače. Poređenje radi i bez njega."
    return
  fi
  rm -rf "$cholmod"
  mkdir -p "$from" "$cholmod/include" "$cholmod/lib"
  local names
  names=$(apt-cache depends libsuitesparse-dev 2> /dev/null |
    grep -oE 'lib(cholmod|amd|colamd|camd|ccolamd|suitesparseconfig)[0-9]+$' | sort -u)
  if [ -z "$names" ] || ! (cd "$from" && apt-get download libsuitesparse-dev $names) > "$build/cholmod.log" 2>&1; then
    rm -rf "$cholmod"
    echo "CHOLMOD nije preuzet (možda treba sudo apt update). Poređenje radi i bez njega."
    return
  fi
  for package in "$from"/*.deb; do dpkg -x "$package" "$from/sve"; done
  cp "$from"/sve/usr/include/suitesparse/{cholmod,SuiteSparse_config}.h "$cholmod/include/"
  for library in cholmod amd colamd camd ccolamd suitesparseconfig; do
    cp -P "$from"/sve/usr/lib/*/lib"$library".so* "$cholmod/lib/"
  done
  local blas
  blas=$(ls "$mkl"/lib/libmkl_rt.so* | head -n 1)
  for library in blas lapack; do
    ln -s "$(readlink -f "$blas")" "$cholmod/lib/lib$library.so.3"
  done
  rm -rf "$from"
}

setup() {
  local with_mkl=1 matrices=(--professor)
  for option in "$@"; do
    case "$option" in
      --sve) matrices=() ;;
      --bez-mkl) with_mkl=0 ;;
      *) stop "Nepoznata opcija: $option (vidi ./run.sh)" ;;
    esac
  done
  for tool in g++ python3 git; do
    command -v "$tool" > /dev/null || stop "Nedostaje $tool. Instalirajte: sudo apt install g++ python3 python3-venv git"
  done
  # cmake i ninja idu u lokalno okruženje ako ih nema na sistemu, pa sudo nije potreban.
  if ! command -v cmake > /dev/null || ! command -v ninja > /dev/null; then
    echo "== cmake i ninja u $tools"
    python3 -m venv "$tools" || stop "Nedostaje python3-venv. Instalirajte: sudo apt install python3-venv"
    "$tools/bin/pip" install --quiet cmake ninja
  fi
  echo "== Eigen"
  [ -n "${P08_EIGEN:-}" ] || [ -e third_party/eigen/Eigen/Core ] || git submodule update --init third_party/eigen
  if [ "$with_mkl" = 1 ] && [ ! -e "$mkl/include/mkl_pardiso.h" ]; then
    echo "== Intel MKL u $mkl (1,1 GB)"
    python3 -m venv "$mkl" || stop "Nedostaje python3-venv. Instalirajte: sudo apt install python3-venv"
    "$mkl/bin/pip" install --quiet mkl-devel mkl-include
  fi
  if [ "$with_mkl" = 1 ] && [ ! -e "$cholmod/include/cholmod.h" ]; then
    echo "== CHOLMOD u $cholmod (3 MB)"
    get_cholmod
  fi
  echo "== Matrice u $data"
  python3 scripts/download_matrices.py --data-dir "$data" "${matrices[@]}"
  echo "Spremno. Dalje: ./run.sh test ili ./run.sh bench --quick"
}

# build_preset PRESET OPCIJE...
build_preset() {
  local preset="$1"
  shift
  need_tools
  [ -e third_party/eigen/Eigen/Core ] || [ -n "${P08_EIGEN:-}" ] || stop "Nema Eigena. Prvo pokrenite ./run.sh setup"
  mkdir -p "$build"
  local options=("$@")
  [ -z "${P08_EIGEN:-}" ] || options+=("-DSSOLVE_EIGEN_DIR=$P08_EIGEN")
  # Ispis ide u fajl, a vidi se samo ako nešto ne uspije.
  if ! { cmake --preset "$preset" -B "$build/$preset" "${options[@]}" && cmake --build "$build/$preset"; } \
    > "$build/$preset.log" 2>&1; then
    tail -n 40 "$build/$preset.log" >&2
    stop "Build nije uspio. Cijeli ispis: $build/$preset.log"
  fi
}

run_tests() {
  echo "== Build za testove (prvi put par minuta)"
  build_preset debug
  ctest --test-dir "$build/debug" --output-on-failure
}

build_release() {
  local options=()
  if [ -e "$mkl/include/mkl_pardiso.h" ]; then
    options=("-DSSOLVE_MKL_DIR=$(cd "$mkl" && pwd)")
  fi
  if [ -e "$cholmod/include/cholmod.h" ]; then
    options+=("-DSSOLVE_CHOLMOD_DIR=$(cd "$cholmod" && pwd)")
  fi
  echo "== Build (prvi put par minuta)"
  build_preset release "${options[@]}"
}

bench() {
  build_release
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" "$@"
}

measure() {
  build_release
  python3 scripts/make_graphs.py "$data"
  local folder
  folder=$(python3 scripts/compare.py --build "$build/release" --data-dir "$data" --where "$@")
  # 1 znači da neki solver nije uspio na nekoj matrici. Ostala mjerenja su i tada dobra.
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" --full "$@" || [ $? = 1 ]
  check | grep -v '^==' | tee "$folder/provjera.txt"
  python3 scripts/make_views.py --build "$build/release" --data-dir "$data" --out "$folder/prikaz"
  echo "Sve je u folderu $folder"
}

measure_cg() {
  build_release
  python3 scripts/make_graphs.py "$data"
  local folder
  folder=$(python3 scripts/compare.py --build "$build/release" --data-dir "$data" --cg --where "$@")
  # 1 znači da CG nije konvergirao na nekoj matrici. To je i rezultat.
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" --cg --full "$@" || [ $? = 1 ]
  # Propusnost memorije sa svakim brojem niti: CG je njom ograničen, pa izvještaj mjeri koliko je iskoristi.
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" --stream "$@"
  echo "Sve je u folderu $folder (cg.csv i propusnost.csv)"
}

# Kako vrijeme i memorija rastu sa veličinom: 3D mreže od 40³ do 250³ tačaka, generisane u memoriji. Direktnom
# solveru faktor 3D mreže raste brže od same matrice, pa se na najvećim preskoči jer ne bi stao u memoriju; CG
# troši memoriju samo za matricu i nekoliko vektora. Svi rade sa svim jezgrama, a rezultat ide u rast.csv.
grow() {
  local folder cores sides="40 60 80 100 120 200" sizes=""
  if [ "${1:-}" = "--sve" ]; then
    sides="40 60 80 100 120 150 200 250"
    shift
  fi
  build_release
  folder=$(python3 scripts/compare.py --build "$build/release" --data-dir "$data" --where "$@")
  # Fizičke jezgre, kako ih broji i scripts/compare.py.
  cores=$(python3 -c 'import os, sys; sys.path.insert(0, "scripts"); import compare
print(compare.cpu_order(os.sched_getaffinity(0))[1])')
  for side in $sides; do sizes+="${sizes:+,}poisson3d:$side"; done
  # 1 znači da neki solver nije uspio ili nije konvergirao. I to je rezultat.
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" --full --matrices "$sizes" \
    --solvers ours-cholesky --threads "$cores" --out "$folder/rast.csv" "$@" || [ $? = 1 ]
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" --full --cg --matrices "$sizes" \
    --solvers eigen-cg,ours-cg,ours-cg-ic0,ours-cg-bj --threads "$cores" --out "$folder/rast.csv" "$@" || [ $? = 1 ]
  echo "Sve je u $folder/rast.csv"
}

# check [IME [NITI]]
check() {
  local name="${1:-}" threads="${2:-1}" file
  build_release
  local files=()
  if [ -z "$name" ]; then
    files=("$data"/pegase_*)
  else
    for file in "$name" "$data/$name" "$data/$name.mtx" "$data/$name.txt" "$data/${name}_complex.txt"; do
      if [ -f "$file" ]; then files=("$file") && break; fi
    done
  fi
  [ -e "${files[0]:-}" ] || stop "Nema matrice ${name:-pegase_*} u folderu $data"
  # Ista memorija za sve solvere, kao u scripts/compare.py.
  local memory="glibc.malloc.hugetlb=1:glibc.malloc.trim_threshold=4000000000:glibc.malloc.mmap_threshold=2000000000"
  for file in "${files[@]}"; do
    echo
    GLIBC_TUNABLES="${GLIBC_TUNABLES:-$memory}" "$build/release/check_against_eigen" "$file" "$threads"
  done
}

views() {
  build_release
  python3 scripts/make_views.py --build "$build/release" --data-dir "$data" "$@"
}

results() {
  local found=0
  for file in results/*/poredjenje.csv results/*/cg.csv results/*/rast.csv; do
    [ -e "$file" ] || continue
    found=1
    echo "=== $file"
    python3 scripts/comparison_table.py "$file"
  done
  [ "$found" = 1 ] || stop "Još nema rezultata. Pokrenite ./run.sh bench --quick"
}

command="${1:-}"
[ $# -eq 0 ] || shift
case "$command" in
  setup) setup "$@" ;;
  test) run_tests ;;
  bench) bench "$@" ;;
  mjerenje) measure "$@" ;;
  cg) measure_cg "$@" ;;
  rast) grow "$@" ;;
  provjera) check "$@" ;;
  prikaz) views "$@" ;;
  rezultati) results ;;
  ui) exec python3 ui/server.py "$@" ;;
  grijanje)
    build_release
    exec python3 ui/server.py --tab grijanje "$@"
    ;;
  all)
    setup "$@"
    run_tests
    bench --quick
    ;;
  *)
    sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"
    [ -z "$command" ] || exit 1
    ;;
esac
