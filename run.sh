#!/usr/bin/env bash
# Sve komande projekta na jednom mjestu. Radi na Linuxu i WSL2.
#
#   ./run.sh setup            alati, Eigen, Intel MKL i profesorove matrice (27 MB)
#   ./run.sh setup --sve      isto, i deset velikih matrica iz SuiteSparsea (nekoliko GB)
#   ./run.sh setup --bez-mkl  bez Intel MKL-a (1,1 GB). Tada nema Eigenovog paralelnog solvera u poređenju
#   ./run.sh test             build sa provjerama memorije i svi testovi
#   ./run.sh bench --quick    poređenje sa Eigenom na profesorovim matricama, oko 1 min
#   ./run.sh bench            poređenje na svim matricama iz foldera data/
#   ./run.sh rezultati        ponovo ispisuje sačuvane tabele
#   ./run.sh ui               prikaz rezultata u browseru
#   ./run.sh all              setup, test i bench --quick
#
# Svoju matricu stavite u data/ (.mtx ili .txt), pa pokrenite ./run.sh bench --matrices IME.
# Ostale opcije poređenja: ./run.sh bench --help
#
# P08_BUILD i P08_DATA mijenjaju foldere za build i matrice, npr. na WSL2 gdje je /mnt/c spor.
# P08_EIGEN i P08_MKL su folderi u kojima već imate Eigen i MKL, ako ih ne želite preuzimati ponovo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

build="${P08_BUILD:-build}"
data="${P08_DATA:-data}"
mkl="${P08_MKL:-$build/mkl}"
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

bench() {
  local options=()
  if [ -e "$mkl/include/mkl_pardiso.h" ]; then
    options=("-DSSOLVE_MKL_DIR=$(cd "$mkl" && pwd)")
  fi
  echo "== Build (prvi put par minuta)"
  build_preset release "${options[@]}"
  python3 scripts/compare.py --build "$build/release" --data-dir "$data" "$@"
}

results() {
  local found=0
  for file in results/*/poredjenje.csv; do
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
  rezultati) results ;;
  ui) exec python3 ui/server.py "$@" ;;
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
